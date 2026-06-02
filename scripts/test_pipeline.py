"""
Phase 1 파이프라인 통합 검증.

진실의 원천: docs/ARCHITECTURE_v1.md §4.
검증 항목:
  [1] 45명 전수 로딩 (sub29 제외, alias 정상)
  [2] 윈도잉 shape (W, H_t, 361), W 가변(68~113), H_t=51
  [3] split: 9-fold subject-wise, 교집합 ∅, full coverage, seed 재현성
  [4] 정규화: train fit, test transform (누수 없음 — 통계 train-only 산출 확인)
  [5] Dataset/DataLoader: 배치 shape, causal seq_mask, 배치 피험자 ⊆ split
  [6] 누수 종합 assert: 배치의 어떤 피험자도 train↔test 교차 없음

실행: python scripts/test_pipeline.py
"""
import os
import sys

# Windows 콘솔 cp949 → UTF-8 (∅ 등 출력)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src", "data"))

from config import load_config                                    # noqa: E402
from mat_loader import list_subject_files, load_subject           # noqa: E402
from windowing import window_subject                              # noqa: E402
from split import make_splits, make_grouped_kfold, assert_full_coverage  # noqa: E402
from dataset import (load_stores, NormStats, make_dataloader)     # noqa: E402


def main():
    cfg = load_config()
    print("=" * 70)
    print("[CFG] snn_T=%d radar_frames=%d temporal_L=%d | enc in=%s resp=%s | split=%s/%d"
          % (cfg.t_dims.snn_T, cfg.t_dims.radar_frames, cfg.t_dims.temporal_L,
             cfg.encoding.input.method, cfg.encoding.resp.method,
             cfg.split.scheme, cfg.split.n_folds))

    files = list_subject_files(cfg.paths.data_dir, cfg.paths.glob_pattern,
                               cfg.exclude_subjects)
    sids = [s for s, _ in files]

    # ── [1] 45명 전수 로딩 + 윈도잉 shape ─────────────────────────────────
    print("=" * 70)
    print("[1+2] 전수 로딩 + 윈도잉 (45명)")
    Ws, alias_subs, Ht_set = [], [], set()
    for sid, fp in files:
        raw = load_subject(fp, cfg.window.n_bins)
        ws = window_subject(raw, cfg.window.half_sec, cfg.fs.uwb,
                            cfg.window.target_radar_frames, cfg.window.n_bins)
        assert ws.com_win.shape == (raw.n_windows, cfg.window.target_radar_frames, 361)
        assert ws.tv_win.shape == ws.com_win.shape
        assert ws.mask.shape == (raw.n_windows, cfg.window.target_radar_frames)
        assert ws.labels.min() >= 0 and ws.labels.max() <= 13
        Ws.append(raw.n_windows)
        Ht_set.add(ws.H_t)
        if raw.bio_gt_field == "biopac_final":
            alias_subs.append(sid)
    print("  subjects loaded =", len(files), "(expect 45)")
    assert len(files) == 45, "sub29 제외 후 45명이어야 함"
    print("  W range = [%d, %d] median=%d total=%d (EDA: 68~113, 중앙98, 합~4332)"
          % (min(Ws), max(Ws), int(np.median(Ws)), sum(Ws)))
    print("  H_t set =", Ht_set, "(expect {51})")
    assert Ht_set == {51}
    print("  biopac_final alias subs =", alias_subs)

    # ── [3] split 검증 + seed 재현성 ──────────────────────────────────────
    print("=" * 70)
    print("[3] split (subject-wise, 누수 ∅, full coverage, seed 재현성)")
    splits = make_splits(sids, cfg.split)
    assert_full_coverage(splits, sids)
    for fs in splits:
        fs.assert_disjoint()
    sizes = [(len(fs.train), len(fs.val), len(fs.test)) for fs in splits]
    print("  folds =", len(splits), "(train,val,test) sizes =", sizes[:3], "...")
    # seed 재현성: 같은 seed 두 번 → 동일 분배
    s1 = make_grouped_kfold(sids, cfg.split.n_folds, cfg.split.seed, True)
    s2 = make_grouped_kfold(sids, cfg.split.n_folds, cfg.split.seed, True)
    assert all(a.test == b.test and a.train == b.train for a, b in zip(s1, s2)), \
        "seed 재현성 실패"
    # 다른 seed → 다른 분배
    s3 = make_grouped_kfold(sids, cfg.split.n_folds, 999, True)
    assert any(a.test != b.test for a, b in zip(s1, s3)), "seed 변화 미반영"
    print("  seed 재현성 OK (동일 seed→동일, 다른 seed→다름)")

    # ── [4+5+6] 정규화 train-only fit + 배치 + 누수 종합 ──────────────────
    print("=" * 70)
    print("[4+5+6] 정규화(train fit) + DataLoader 배치 + 누수 assert (fold0)")
    fs0 = splits[0]
    # 메모리 절약: fold0 train 8명 + val + test 로드
    train_subset = fs0.train[:8]
    to_load = train_subset + fs0.val + fs0.test
    stores = load_stores(cfg, to_load)
    train_avail = [s for s in fs0.train if s in stores]

    # 누수 검증 A: 정규화 통계는 train 피험자로만 산출
    norm = NormStats.fit(stores, train_avail, cfg.normalization.method,
                         cfg.normalization.eps)
    # test 피험자로 fit 하면 통계가 달라져야(=test 정보 미반영 확인)
    norm_test = NormStats.fit(stores, fs0.test, cfg.normalization.method,
                              cfg.normalization.eps)
    assert not np.allclose(norm.mean, norm_test.mean), \
        "train/test 통계가 동일? 누수 의심"
    print("  norm: per-bin mean[:2]=%s std[:2]=%s (train-only fit, test와 상이 확인)"
          % (norm.mean[:2], norm.std[:2]))

    # 배치 + causal mask
    dl_test = make_dataloader(stores, fs0.test, cfg, norm, train=False)
    batch = next(iter(dl_test))
    B = batch["input_spike"].shape[0]
    L = cfg.t_dims.temporal_L
    assert batch["input_spike"].shape == (B, L, 2, 51, 361), batch["input_spike"].shape
    assert batch["frame_mask"].shape == (B, L, 51)
    assert batch["seq_mask"].shape == (B, L)
    assert batch["resp_gt"].shape[1] == int(round(2 * cfg.window.half_sec * cfg.fs.biopac))
    # causal: seq_mask 의 마지막(현재 t)은 항상 True
    assert bool(batch["seq_mask"][:, -1].all()), "현재 t seq_mask 가 False?"
    print("  batch input_spike =", tuple(batch["input_spike"].shape),
          "(B,L,2,H_t,361)")
    print("  resp_gt =", tuple(batch["resp_gt"].shape), "seq_mask last all-True OK")

    # 누수 검증 B: test 로더의 모든 배치 피험자 ⊆ test, train 과 교차 0
    test_subs_seen = set()
    for b in dl_test:
        test_subs_seen |= set(b["sub_id"])
    assert test_subs_seen.issubset(set(fs0.test)), "test 로더에 비-test 피험자!"
    assert test_subs_seen.isdisjoint(set(fs0.train)), "test↔train 누수!"
    print("  test 로더 피험자 =", sorted(test_subs_seen), "⊆ test, train과 ∅")

    # train 로더도 동일 검증 (subset)
    dl_train = make_dataloader(stores, train_avail, cfg, norm, train=True)
    train_subs_seen = set()
    for b in dl_train:
        train_subs_seen |= set(b["sub_id"])
    assert train_subs_seen.isdisjoint(set(fs0.test)), "train↔test 누수!"
    print("  train 로더 피험자 ∩ test = ∅ OK")

    print("=" * 70)
    print("ALL PIPELINE CHECKS PASSED ✓ (누수 없음, shape 계약 충족)")


if __name__ == "__main__":
    main()
