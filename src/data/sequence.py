"""
Temporal 시퀀스 — causal [t-L+1 .. t], 같은 피험자 연속 윈도우만.

진실의 원천: ARCHITECTURE §4 (causal, 피험자 경계 안 넘음, 시작부 pad+mask),
            reference_port_notes §3-4 (temporal_L), §3-5 (Temporal Transformer 입력).

규칙 (계약):
  - 윈도우 인덱스 t 에 대해 시퀀스 = 윈도우 [t-L+1, ..., t] (L = temporal_L).
  - **같은 피험자 내 연속 윈도우**만. 피험자 경계를 넘지 않음.
  - 시작부 t < L-1 은 앞쪽을 pad + seq_mask=False 로 표시.
  - 타깃(label/resp GT/rr) 은 항상 시퀀스의 마지막(=현재 t) 윈도우 기준.

이 모듈은 인덱스 매핑만 생성한다(메모리 절약). 실제 텐서 게더는 dataset.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class SeqIndex:
    """
    한 학습 샘플의 인덱스 매핑.
      sub_id       : 피험자
      target_w     : 현재 윈도우 t (라벨/GT 기준)
      member_w     : 길이 L 의 윈도우 인덱스 [t-L+1..t] (pad 자리는 target_w 로 채우되 mask=False)
      seq_mask     : (L,) bool — True=실제 윈도우, False=pad(피험자 시작부)
    """
    sub_id: str
    target_w: int
    member_w: List[int]
    seq_mask: List[bool]


def build_sequence_indices(sub_id: str, W: int, L: int) -> List[SeqIndex]:
    """
    피험자 한 명 (윈도우 0..W-1) 에 대해 causal 시퀀스 인덱스 리스트 생성.
    모든 윈도우 t 가 타깃 1개씩 → W 개 샘플.
    피험자 경계는 W 내부로 한정되므로 자연히 안 넘음.

    L=3, t=0 예시: member=[0,0,0], mask=[F,F,T] (앞 2개 pad).
    L=3, t=5 예시: member=[3,4,5], mask=[T,T,T].
    """
    assert L >= 1
    out: List[SeqIndex] = []
    for t in range(W):
        members: List[int] = []
        masks: List[bool] = []
        for off in range(L - 1, -1, -1):     # off = L-1 .. 0 → 윈도우 t-off
            idx = t - off
            if idx < 0:
                members.append(t)            # pad: 임의(현재) 인덱스, mask=False
                masks.append(False)
            else:
                members.append(idx)
                masks.append(True)
        assert members[-1] == t and masks[-1] is True   # 마지막 = 현재 t, 항상 유효
        out.append(SeqIndex(sub_id=sub_id, target_w=t, member_w=members, seq_mask=masks))
    return out


if __name__ == "__main__":
    seqs = build_sequence_indices("sub01", W=6, L=3)
    print(f"W=6 L=3 → {len(seqs)} samples")
    for s in seqs:
        print(f"  t={s.target_w}: member={s.member_w} mask={[int(m) for m in s.seq_mask]}")
    # 누수 검증: 어떤 member 도 음수/W초과 없음, 마지막=현재
    for s in seqs:
        assert all(0 <= m < 6 for m in s.member_w)
        assert s.member_w[-1] == s.target_w
    print("causal + 경계 OK")
