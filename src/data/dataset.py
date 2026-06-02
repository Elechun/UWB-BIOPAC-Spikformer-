"""
Dataset / DataLoader / 정규화 — 멀티태스크 배치.

진실의 원천:
  - ARCHITECTURE §3 (모델 입력), §4 (정규화 train-only fit, 누수 금지)
  - reference_port_notes §3-1 (입력 shape (B,1,H_t,361)), §3-5 (Temporal L)
  - reports/eda/eda_full.md §6 (split·encoding·imputation 권고)

핵심:
  1. SubjectWindowStore : 피험자별 윈도잉 결과를 메모리에 보관(numpy). 한 번 로드.
  2. NormStats          : per-bin/global z-score 통계. **train 피험자로만 fit**(누수 금지).
  3. UWBWindowDataset   : (피험자, 시퀀스 인덱스) → 한 샘플 dict (torch tensor).
  4. collate_fn         : 가변 H_t/시퀀스 pad+mask 배치.

한 샘플 dict (docstring 계약):
  input_spike : (L, 2, H_t, 361) f32  — com/tv 윈도우 시퀀스, 인코딩됨. ch0=com, ch1=tv.
  frame_mask  : (L, H_t)        bool  — 윈도우 내 유효 프레임 (윈도잉 pad)
  seq_mask    : (L,)            bool  — 시퀀스 유효 윈도우 (피험자 시작부 pad; causal)
  label       : scalar int  [0..13]   — 현재 t 위치 GT (Head1)
  snr_com     : (L,)  f32 / snr_tv (L,) f32  — 게이트 입력(윈도우 스칼라)
  pb_com      : (L,)  int / pb_tv (L,) int   — peak bin(시퀀스)
  resp_gt     : (L_resp,) f32  — 현재 t 호흡 GT segment (인코딩 전 파형 또는 인코딩 spike)
  resp_radar_com/tv : (H_t_resp,) f32 — 현재 t 레이더 1D 호흡(Path B 입력 후보)
  rr_bio      : scalar f32  [BPM]      — 전역 BPM GT(현재 t 동일값).
                  R3 주의: 3s 윈도우는 BPM 추정에 짧음 → 윈도우별 BPM 대신 전역 rr_bio 사용이
                  의도된 설계(코드 변경 불요). 평가는 호흡 특징(peak interval/ZCR/BPM) 기준.
  sub_id      : str (디버그/per-subject 분해용)
  target_w    : int

배치 (collate): 위 dict 의 텐서를 stack, str/int 는 리스트.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from alignment import extract_radar_resp, resp_gt_segments
from config import DataConfig
from encoding import encode_input, encode_resp
from mat_loader import SubjectRaw, list_subject_files, load_subject
from sequence import SeqIndex, build_sequence_indices
from windowing import WindowedSubject, window_subject


# ── 피험자 윈도우 저장소 ────────────────────────────────────────────────────
@dataclass
class SubjectWindowStore:
    """
    한 피험자의 윈도잉 + 정렬 산출물 (numpy, 인코딩 전 raw float).
    정규화/인코딩은 Dataset.__getitem__ 에서 적용(train 통계 의존).
    """
    sub_id: str
    com_win: np.ndarray   # (W, H_t, 361) f32 (정규화 전)
    tv_win: np.ndarray    # (W, H_t, 361)
    frame_mask: np.ndarray  # (W, H_t) bool
    labels: np.ndarray    # (W,) int
    snr_com: np.ndarray   # (W,) f32
    snr_tv: np.ndarray    # (W,)
    pb_com: np.ndarray    # (W,) int
    pb_tv: np.ndarray     # (W,)
    resp_gt: np.ndarray   # (W, L_resp) f64  호흡 GT 파형
    resp_com: np.ndarray  # (W, H_t_resp) f64 레이더 1D 호흡(com)
    resp_tv: np.ndarray   # (W, H_t_resp) f64
    rr_bio: float

    @property
    def W(self) -> int:
        return self.com_win.shape[0]


def build_store(raw: SubjectRaw, cfg: DataConfig) -> SubjectWindowStore:
    """SubjectRaw → SubjectWindowStore (윈도잉 + 호흡 정렬)."""
    ws: WindowedSubject = window_subject(
        raw, cfg.window.half_sec, cfg.fs.uwb,
        cfg.window.target_radar_frames, cfg.window.n_bins)
    L_resp = int(round(2 * cfg.window.half_sec * cfg.fs.biopac))  # 750 (250Hz×3s)
    resp_gt = resp_gt_segments(raw, cfg.window.half_sec, L_resp)
    resp_com = extract_radar_resp(raw, "com", cfg.resp_extraction,
                                  cfg.window.half_sec,
                                  cfg.window.target_radar_frames, cfg.fs.uwb)
    resp_tv = extract_radar_resp(raw, "tv", cfg.resp_extraction,
                                 cfg.window.half_sec,
                                 cfg.window.target_radar_frames, cfg.fs.uwb)
    return SubjectWindowStore(
        sub_id=raw.sub_id,
        com_win=ws.com_win, tv_win=ws.tv_win, frame_mask=ws.mask,
        labels=ws.labels, snr_com=ws.snr_com, snr_tv=ws.snr_tv,
        pb_com=ws.pb_com, pb_tv=ws.pb_tv,
        resp_gt=resp_gt, resp_com=resp_com, resp_tv=resp_tv,
        rr_bio=raw.rr_bio,
    )


def load_stores(cfg: DataConfig, subject_ids: Optional[List[str]] = None
                ) -> Dict[str, SubjectWindowStore]:
    """피험자 ID 목록 → {sub_id: SubjectWindowStore}. subject_ids=None 이면 전체(sub29 제외)."""
    files = list_subject_files(cfg.paths.data_dir, cfg.paths.glob_pattern,
                               cfg.exclude_subjects)
    want = set(subject_ids) if subject_ids is not None else None
    out: Dict[str, SubjectWindowStore] = {}
    for sid, fp in files:
        if want is not None and sid not in want:
            continue
        raw = load_subject(fp, cfg.window.n_bins)
        out[sid] = build_store(raw, cfg)
    return out


# ── 정규화 (train fold 통계로만 fit; ARCHITECTURE §4) ───────────────────────
@dataclass
class NormStats:
    """
    per-bin 또는 global z-score 통계. **train 피험자로만 fit** (test 누수 금지).
    method='none' 이면 항등.
    com/tv 합쳐 한 통계 (입력 채널 공유; 모델 in_channels=1).
    """
    method: str
    mean: np.ndarray   # (361,) or (1,)
    std: np.ndarray
    eps: float

    @staticmethod
    def fit(stores: Dict[str, SubjectWindowStore], train_ids: List[str],
            method: str, eps: float) -> "NormStats":
        if method == "none":
            return NormStats("none", np.zeros(1, np.float32), np.ones(1, np.float32), eps)
        # train 피험자의 유효 프레임만 누적 (frame_mask=True)
        # com/tv 둘 다 사용 (채널 공유 통계)
        sums = None
        sqs = None
        count = 0
        n_bins = None
        for sid in train_ids:
            st = stores[sid]
            for win in (st.com_win, st.tv_win):
                m = st.frame_mask                     # (W, H_t)
                flat = win[m]                          # (n_valid, 361)
                if n_bins is None:
                    n_bins = flat.shape[1]
                    if method == "per_bin_zscore":
                        sums = np.zeros(n_bins, np.float64)
                        sqs = np.zeros(n_bins, np.float64)
                    else:  # global
                        sums = np.zeros(1, np.float64)
                        sqs = np.zeros(1, np.float64)
                if method == "per_bin_zscore":
                    sums += flat.sum(axis=0)
                    sqs += (flat.astype(np.float64) ** 2).sum(axis=0)
                    count += flat.shape[0]
                else:
                    sums += flat.sum()
                    sqs += (flat.astype(np.float64) ** 2).sum()
                    count += flat.size
        mean = (sums / max(count, 1)).astype(np.float32)
        var = (sqs / max(count, 1)) - mean.astype(np.float64) ** 2
        std = np.sqrt(np.maximum(var, 0)).astype(np.float32)
        return NormStats(method, mean, std, eps)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """x: (..., 361). per-bin/global z-score. 누수 없음(통계는 train fit)."""
        if self.method == "none":
            return x.astype(np.float32, copy=False)
        return ((x - self.mean) / (self.std + self.eps)).astype(np.float32)


# ── Dataset ─────────────────────────────────────────────────────────────────
class UWBWindowDataset(Dataset):
    """
    멀티태스크 윈도우 시퀀스 Dataset.

    한 샘플 = 한 (피험자, target 윈도우 t) 의 causal 시퀀스 [t-L+1..t].
    정규화는 norm(=train fit) 으로 transform, 인코딩은 cfg.encoding 으로 적용.

    __getitem__ 반환 dict (텐서; shape 계약은 모듈 docstring 참조).
    """

    def __init__(self, stores: Dict[str, SubjectWindowStore], subject_ids: List[str],
                 cfg: DataConfig, norm: NormStats):
        self.stores = stores
        self.cfg = cfg
        self.norm = norm
        self.L = cfg.t_dims.temporal_L
        # 시퀀스 인덱스 평탄화 (피험자 경계 준수)
        self.index: List[SeqIndex] = []
        for sid in subject_ids:
            assert sid in stores, f"{sid} not loaded"
            W = stores[sid].W
            self.index.extend(build_sequence_indices(sid, W, self.L))

    def __len__(self) -> int:
        return len(self.index)

    def _encode_window_stack(self, st: SubjectWindowStore,
                             member_w: List[int]) -> np.ndarray:
        """
        member 윈도우들 → (L, 2, H_t, 361) 인코딩 텐서.
        정규화 후 인코딩. ch0=com, ch1=tv.
        """
        cfg = self.cfg
        L = self.L
        H_t = cfg.window.target_radar_frames
        out = np.zeros((L, 2, H_t, cfg.window.n_bins), dtype=np.float32)
        for li, w in enumerate(member_w):
            com = self.norm.transform(st.com_win[w])   # (H_t, 361)
            tv = self.norm.transform(st.tv_win[w])
            fm = st.frame_mask[w]                       # (H_t,) bool, True=유효
            # FIX 1 (H3): pad 프레임 마스킹으로 delta 경계 가짜 spike 제거. time_axis=0 (H_t).
            com_e = encode_input(com, cfg.encoding.input.method,
                                 delta_threshold=cfg.encoding.input.delta_threshold,
                                 threshold_value=cfg.encoding.input.threshold_value,
                                 threshold_sigma=cfg.encoding.input.threshold_sigma,
                                 time_axis=0, frame_mask=fm)   # H_t 는 0번 축
            tv_e = encode_input(tv, cfg.encoding.input.method,
                                delta_threshold=cfg.encoding.input.delta_threshold,
                                threshold_value=cfg.encoding.input.threshold_value,
                                threshold_sigma=cfg.encoding.input.threshold_sigma,
                                time_axis=0, frame_mask=fm)
            out[li, 0] = com_e
            out[li, 1] = tv_e
        return out

    def __getitem__(self, i: int) -> Dict:
        cfg = self.cfg
        si = self.index[i]
        st = self.stores[si.sub_id]
        member = si.member_w
        t = si.target_w

        input_spike = self._encode_window_stack(st, member)        # (L,2,H_t,361)
        frame_mask = st.frame_mask[member].astype(bool)            # (L, H_t)
        seq_mask = np.array(si.seq_mask, dtype=bool)               # (L,)
        snr_com = st.snr_com[member].astype(np.float32)            # (L,)
        snr_tv = st.snr_tv[member].astype(np.float32)
        pb_com = st.pb_com[member].astype(np.int64)
        pb_tv = st.pb_tv[member].astype(np.int64)

        # 호흡 GT (현재 t). 인코딩(spike-vs-spike A안) 적용.
        resp_gt_wave = st.resp_gt[t].astype(np.float32)            # (L_resp,)
        resp_gt = encode_resp(resp_gt_wave, cfg.encoding.resp.method,
                              threshold_value=cfg.encoding.resp.threshold_value)
        resp_com = st.resp_com[t].astype(np.float32)               # (H_t_resp,)
        resp_tv = st.resp_tv[t].astype(np.float32)

        return {
            "input_spike": torch.from_numpy(input_spike),          # (L,2,H_t,361) f32
            "frame_mask": torch.from_numpy(frame_mask),            # (L,H_t) bool
            "seq_mask": torch.from_numpy(seq_mask),                # (L,) bool
            "label": torch.tensor(int(st.labels[t]), dtype=torch.long),
            "snr_com": torch.from_numpy(snr_com),                  # (L,)
            "snr_tv": torch.from_numpy(snr_tv),
            "pb_com": torch.from_numpy(pb_com),                    # (L,)
            "pb_tv": torch.from_numpy(pb_tv),
            "resp_gt": torch.from_numpy(resp_gt),                  # (L_resp,)
            "resp_radar_com": torch.from_numpy(resp_com),          # (H_t_resp,)
            "resp_radar_tv": torch.from_numpy(resp_tv),
            "rr_bio": torch.tensor(float(st.rr_bio), dtype=torch.float32),
            "sub_id": si.sub_id,
            "target_w": t,
        }


# ── collate ─────────────────────────────────────────────────────────────────
def collate_fn(batch: List[Dict]) -> Dict:
    """
    멀티태스크 배치 collate. H_t/L_resp 는 config 고정 폭이라 단순 stack.
    (가변 H_t 가 생기면 여기서 pad+mask; 현 윈도잉은 고정 H_t 보장.)
    텐서 키 → stack, str/int 메타 → 리스트.
    """
    out: Dict = {}
    tensor_keys = ["input_spike", "frame_mask", "seq_mask", "label",
                   "snr_com", "snr_tv", "pb_com", "pb_tv",
                   "resp_gt", "resp_radar_com", "resp_radar_tv", "rr_bio"]
    for k in tensor_keys:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    out["sub_id"] = [b["sub_id"] for b in batch]
    out["target_w"] = [b["target_w"] for b in batch]
    return out


def make_dataloader(stores: Dict[str, SubjectWindowStore], subject_ids: List[str],
                    cfg: DataConfig, norm: NormStats, train: bool) -> DataLoader:
    ds = UWBWindowDataset(stores, subject_ids, cfg, norm)
    return DataLoader(
        ds,
        batch_size=cfg.loader.batch_size,
        shuffle=(cfg.loader.shuffle_train and train),
        num_workers=cfg.loader.num_workers,
        drop_last=(cfg.loader.drop_last and train),
        collate_fn=collate_fn,
    )


def class_weights(stores: Dict[str, SubjectWindowStore], train_ids: List[str],
                  num_classes: int) -> torch.Tensor:
    """train 분포 기반 inverse-freq 가중치 (옵션, EDA R9: 균형이라 기본 미사용).

    FIX 4: 이 함수와 cfg.class_balance.use_weighted_ce 는 **Phase 2+ loss(CE) 에서 소비**
           예정. 현 Phase 1 파이프라인 자체는 호출하지 않음(데드 아님 — 의도된 후속용).
    """
    counts = np.zeros(num_classes, dtype=np.float64)
    for sid in train_ids:
        c = np.bincount(stores[sid].labels, minlength=num_classes)
        counts += c
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


if __name__ == "__main__":
    from split import make_splits, assert_full_coverage
    cfg = load_config_for_main = None
    from config import load_config
    cfg = load_config()
    files = list_subject_files(cfg.paths.data_dir, cfg.paths.glob_pattern,
                               cfg.exclude_subjects)
    sids = [s for s, _ in files]
    splits = make_splits(sids, cfg.split)
    assert_full_coverage(splits, sids)
    fs = splits[0]
    # 메모리/시간 절약: fold0 의 train 일부 + val + test 만 로드
    sub_load = fs.train[:6] + fs.val + fs.test
    print(f"loading {len(sub_load)} subjects (subset of fold0) ...")
    stores = load_stores(cfg, sub_load)
    train_avail = [s for s in fs.train if s in stores]
    norm = NormStats.fit(stores, train_avail, cfg.normalization.method, cfg.normalization.eps)
    print(f"norm method={norm.method} mean[:3]={norm.mean[:3]} std[:3]={norm.std[:3]}")
    dl = make_dataloader(stores, fs.test, cfg, norm, train=False)
    batch = next(iter(dl))
    print("=== one batch (test) ===")
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:16s} {tuple(v.shape)} {v.dtype}")
        else:
            print(f"  {k:16s} list len={len(v)} e.g.{v[:3]}")
    # 누수 assert: 배치 sub_id 가 모두 test set
    assert set(batch["sub_id"]).issubset(set(fs.test)), "배치에 비-test 피험자 혼입!"
    print("배치 피험자 ⊆ test: OK")
