"""
Subject-wise split — 누수 방지 핵심.

진실의 원천: ARCHITECTURE §4 (subject-wise, 교집합 ∅), §7 (EDA 권고 Grouped 9-fold).

규칙 (계약):
  - 분할 단위 = **피험자**. 윈도우 단위 랜덤 split 절대 금지.
  - train/val/test 피험자 교집합 = ∅ (assert 로 강제).
  - 재현성: seed 고정, fold 인덱스 결정적.
  - scheme: grouped_kfold (기본 9-fold, 5명/fold) | loso (1명 test).
  - 정규화 통계는 train 피험자로만 fit (dataset.py 에서 강제) — 여기선 피험자 ID만 분배.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class FoldSplit:
    """한 fold 의 피험자 ID 분배 (교집합 ∅ 보장)."""
    fold: int
    train: List[str]
    val: List[str]
    test: List[str]

    def assert_disjoint(self) -> None:
        s_tr, s_va, s_te = set(self.train), set(self.val), set(self.test)
        assert s_tr.isdisjoint(s_te), f"fold {self.fold}: train∩test 누수!"
        assert s_tr.isdisjoint(s_va), f"fold {self.fold}: train∩val 누수!"
        assert s_va.isdisjoint(s_te), f"fold {self.fold}: val∩test 누수!"
        assert len(self.test) > 0, f"fold {self.fold}: empty test"


def _deterministic_order(subject_ids: List[str], seed: int) -> List[str]:
    """seed 고정 셔플 (결정적)."""
    ids = sorted(subject_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    return [ids[i] for i in perm]


def make_grouped_kfold(subject_ids: List[str], n_folds: int, seed: int,
                       val_within_train: bool = True) -> List[FoldSplit]:
    """
    Grouped K-fold (피험자 단위). 각 fold: 1 그룹 = test, (옵션) 다음 그룹 = val,
    나머지 = train. 교집합 ∅.

    45명 / 9-fold → 5명/fold (EDA 권고).
    """
    ordered = _deterministic_order(subject_ids, seed)
    n = len(ordered)
    assert n_folds >= 2 and n_folds <= n
    # 균등 분배 (np.array_split: 나머지는 앞쪽 fold 가 1명 더)
    groups = [list(g) for g in np.array_split(np.array(ordered, dtype=object), n_folds)]
    groups = [[str(x) for x in g] for g in groups]

    splits: List[FoldSplit] = []
    for k in range(n_folds):
        test = groups[k]
        if val_within_train:
            val = groups[(k + 1) % n_folds]
            train = [s for j, g in enumerate(groups) if j not in (k, (k + 1) % n_folds)
                     for s in g]
        else:
            val = []
            train = [s for j, g in enumerate(groups) if j != k for s in g]
        fs = FoldSplit(fold=k, train=train, val=val, test=test)
        fs.assert_disjoint()
        splits.append(fs)
    return splits


def make_loso(subject_ids: List[str], seed: int,
              val_within_train: bool = True) -> List[FoldSplit]:
    """
    Leave-One-Subject-Out. 각 fold: 1명 test, (옵션) 1명 val, 나머지 train.
    fold 수 = N(피험자 수). 교집합 ∅.
    """
    ordered = _deterministic_order(subject_ids, seed)
    n = len(ordered)
    splits: List[FoldSplit] = []
    for k in range(n):
        test = [ordered[k]]
        if val_within_train:
            val = [ordered[(k + 1) % n]]
            train = [s for j, s in enumerate(ordered) if j not in (k, (k + 1) % n)]
        else:
            val = []
            train = [s for j, s in enumerate(ordered) if j != k]
        fs = FoldSplit(fold=k, train=train, val=val, test=test)
        fs.assert_disjoint()
        splits.append(fs)
    return splits


def make_splits(subject_ids: List[str], cfg_split) -> List[FoldSplit]:
    """config.split 디스패처."""
    if cfg_split.scheme == "grouped_kfold":
        return make_grouped_kfold(subject_ids, cfg_split.n_folds, cfg_split.seed,
                                  cfg_split.val_within_train)
    if cfg_split.scheme == "loso":
        return make_loso(subject_ids, cfg_split.seed, cfg_split.val_within_train)
    raise ValueError(f"unknown split scheme {cfg_split.scheme}")


def assert_full_coverage(splits: List[FoldSplit], subject_ids: List[str]) -> None:
    """모든 피험자가 정확히 한 번씩 test 에 등장하는지 (K-fold/LOSO 공통)."""
    all_ids = set(subject_ids)
    test_union: set = set()
    for fs in splits:
        assert test_union.isdisjoint(fs.test), f"fold {fs.fold}: test 중복 등장!"
        test_union |= set(fs.test)
    assert test_union == all_ids, \
        f"test coverage 불완전: missing {all_ids - test_union}"


if __name__ == "__main__":
    from config import load_config
    from mat_loader import list_subject_files
    cfg = load_config()
    files = list_subject_files(cfg.paths.data_dir, cfg.paths.glob_pattern,
                               cfg.exclude_subjects)
    sids = [s for s, _ in files]
    print(f"subjects = {len(sids)}")
    splits = make_splits(sids, cfg.split)
    assert_full_coverage(splits, sids)
    print(f"scheme={cfg.split.scheme} folds={len(splits)}")
    for fs in splits:
        print(f"  fold {fs.fold}: train={len(fs.train)} val={len(fs.val)} "
              f"test={len(fs.test)} -> test={fs.test}")
    print("ALL FOLDS DISJOINT + FULL COVERAGE: OK")
