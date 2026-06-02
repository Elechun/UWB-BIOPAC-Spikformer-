"""
UWB-SNN 멀티태스크 손실 (Phase 2).

진실의 원천: docs/ARCHITECTURE_v1.md §3 (L = α·CE(loc)+β·CE(act)+γ·L_resp, v1 β=0).

모듈:
    resp      : L_resp (위상불변 corr + BPM 회귀; van Rossum / soft-DTW 훅).
    multitask : MultiTaskLoss (위 항 가중합).
"""
