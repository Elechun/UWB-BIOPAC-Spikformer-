"""
Heads — Head1(위치 14cls) / Head2(활동 2cls 스캐폴드) / Head3(호흡 spike).
신규 구현 (reference_port_notes §3-5, §4 "신규 구현").

계약: ARCHITECTURE §3 / §3-1.
  - Head1: Linear(C, 14), CE.
  - Head2: Linear(C, 2), 스캐폴드 — forward 는 하되 loss β=0 휴면 (R4 순환구조).
  - Head3(호흡, spike 도메인): 결합된 1D 호흡 → spike train + pred_bpm 회귀.

Head3 설계 결정(§3-1 미명시 → 구현자 기본, 근거):
  - 입력: gate 결합 1D 호흡 resp_1d (B, T_resp).  T_resp = resp_radar 프레임수 H_t_resp(=51).
  - spike 인코딩: **학습형 1D conv → LIF** (threshold encoding 의 미분가능 버전).
      resp_1d → unsqueeze(ch=1) → Conv1d(1→hidden,k=5,p=2) → BN1d → LIF(snn_T repeat)
      → Conv1d(hidden→1,k=5,p=2) → BN1d → LIF → spike_train (B, T_resp), 값∈{0,1} (LIF 출력).
      reference rate-coding 패턴과 동일하게 snn_T repeat 후 T평균하지 않고, 마지막 LIF 의
      spike 를 T평균(soft spike rate ∈[0,1])해 GT(threshold spike)와 비교.
      → L_resp(A) van Rossum / (B) corr 모두 (B,T_resp) soft-spike 로 동작.
  - pred_bpm: spike_train 또는 중간 feature 의 global pool → Linear → scalar (BPM 회귀).
      R3: per-window BPM 불안정 → 전역 rr_bio 와 비교 (loss resp.py).
  - GT resp_gt 는 데이터 단에서 threshold 인코딩됨(spike, L_resp=750). pred 와 길이 다를 수
    있어 loss 단에서 interpolate 정렬 (resp.py). 여기서는 pred 의 native 길이 반환.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from spikingjelly.clock_driven.neuron import MultiStepLIFNode


class Head1(nn.Module):
    """위치 14-class. CE. 입력 (B,C) → (B,14)."""

    def __init__(self, dim: int, num_classes: int = 14):
        super().__init__()
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class Head2(nn.Module):
    """활동 2-class 스캐폴드 (정지/이동). v1 β=0 휴면. forward 는 동작. 입력 (B,C) → (B,2)."""

    def __init__(self, dim: int, num_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class Head3(nn.Module):
    """
    호흡(spike 도메인) head. 결합 1D 호흡 → soft spike train (B, T_resp) + pred_bpm (B,).

    Args:
        hidden : Conv1d 채널 (기본 16, 경량).
        snn_T  : LIF 시뮬 스텝 (입력 repeat). spikformer snn_T 와 같은 값 권장(config).
        backend, tau : LIF.

    forward(resp_1d: (B, T_resp)) -> dict:
        spike_train : (B, T_resp) ∈[0,1] (snn_T 평균 soft spike rate, 미분가능)
        pred_bpm    : (B,)        호흡률 회귀 (BPM)
    """

    def __init__(self, hidden: int = 16, snn_T: int = 4, backend: str = "torch", tau: float = 2.0):
        super().__init__()
        self.snn_T = snn_T
        self.conv1 = nn.Conv1d(1, hidden, kernel_size=5, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.lif1 = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        self.conv2 = nn.Conv1d(hidden, 1, kernel_size=5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(1)
        self.lif2 = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        # BPM 회귀: hidden feature 의 global pool → scalar.
        self.bpm_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        # FIX H2: pred_bpm 초기 스케일 정합. 초기 pred_bpm≈0 vs rr_bio≈21 → BPM_MSE≈440 폭발해
        #   corr(0~1)·CE(≈2.6) 를 압도(실측 λ·bpm=40.8). 마지막 Linear bias 를 EDA 전역 평균
        #   BPM(≈21.1, eda_full.md §7)로 init 하여 초기 BPM_MSE 를 자릿수 맞춤(수백→수십 이하).
        #   ※ 이는 **초기 스케일 정합**만. λ_bpm 적정 가중은 results 단계 튜닝 대상(model.yaml).
        with torch.no_grad():
            self.bpm_head[-1].bias.fill_(21.1)

    def forward(self, resp_1d: torch.Tensor) -> dict:
        # resp_1d: (B, T_resp)
        B, T_resp = resp_1d.shape
        x = resp_1d.unsqueeze(1)                       # (B, 1, T_resp)
        x = self.bn1(self.conv1(x))                    # (B, hidden, T_resp)
        # snn_T repeat → (snn_T, B, hidden, T_resp)
        xr = x.unsqueeze(0).repeat(self.snn_T, 1, 1, 1)
        s1 = self.lif1(xr)                             # (snn_T, B, hidden, T_resp) spike

        # BPM: hidden feature spike 의 시간평균 + T평균 → (B, hidden) → scalar
        bpm_feat = s1.mean(0).mean(-1)                 # (B, hidden)
        pred_bpm = self.bpm_head(bpm_feat).squeeze(-1) # (B,)

        # 2nd conv on per-T spike (flatten snn_T into batch for conv/bn)
        s1_flat = s1.flatten(0, 1)                     # (snn_T*B, hidden, T_resp)
        y = self.bn2(self.conv2(s1_flat))              # (snn_T*B, 1, T_resp)
        y = y.reshape(self.snn_T, B, 1, T_resp)
        s2 = self.lif2(y)                              # (snn_T, B, 1, T_resp) spike
        spike_train = s2.mean(0).squeeze(1)            # (B, T_resp) soft spike rate ∈[0,1]

        return {"spike_train": spike_train, "pred_bpm": pred_bpm}
