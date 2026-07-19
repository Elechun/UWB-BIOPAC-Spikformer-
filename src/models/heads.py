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

    def __init__(self, hidden: int = 16, snn_T: int = 4, backend: str = "torch", tau: float = 2.0,
                 input_is_spike: bool = False, bpm_bias_init: float = 0.0, in_channels: int = 1):
        """
        input_is_spike : v2 면 입력 resp_1d 가 이미 SpikeEncoder1D 의 soft spike train.
          이 경우 1st LIF 인코딩 단계(conv1+lif1) 는 그대로 두되 입력이 spike 라 첫 LIF 는
          spike→spike 변환(특징추출)로 동작(의미 동일, shape 동일). v2 에서도 conv 특징은 필요.
        bpm_bias_init : pred_bpm 마지막 Linear bias 초기값.
          v2 처방(§3-2): rr_bio z-score 정규화 후 MSE → GT 평균≈0 이므로 bias_init=0
          (21.1 제거). 정규화 안 쓰는 v1 호환이면 21.1 로 줄 수 있음.
        in_channels : ★ dual_radar(2026-06-15): 직교 두 레이더 멀티채널 입력 수(K). 1=기존 1D.
          K>1 이면 [α-blended, com, tv, |z|, cross] 등을 conv1 이 동시에 받아 학습형 결합.
        """
        super().__init__()
        self.snn_T = snn_T
        self.input_is_spike = input_is_spike
        self.in_channels = in_channels
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.lif1 = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        self.conv2 = nn.Conv1d(hidden, 1, kernel_size=5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(1)
        self.lif2 = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        # BPM 회귀: hidden feature 의 global pool → scalar.
        self.bpm_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        # v2 (§3-2 BPM 처방): bias init 21.1 제거(상수해 붕괴 방지). rr_bio z-score 정규화로
        #   GT 평균≈0 → bias_init=0. (v1 호환: bpm_bias_init=21.1 가능, model.yaml 결정.)
        with torch.no_grad():
            self.bpm_head[-1].bias.fill_(bpm_bias_init)

    def forward(self, resp_1d: torch.Tensor, cond_film=None) -> dict:
        # resp_1d: (B, T_resp) 또는 (B, K, T_resp). cond_film: optional (gamma,beta) FiLM.
        # ★ FIX (AMP, 2026-06-03): 입력 resp_1d 는 매우 작은 호흡 신호(raw BPF·band 병합,
        #   std~0.002~0.02). fp16 에서 conv/BN 통계가 underflow→gate/head3.conv1 grad NaN
        #   (실측 v1·v2 AMP). 입력 conv/BN block 을 fp32 강제(autocast off)해 수치안정.
        #   비용 작음(K·hidden16·T51). 결과 spike·BPM 동일 의미.
        if resp_1d.dim() == 2:
            B, T_resp = resp_1d.shape
            x = resp_1d.unsqueeze(1)                   # (B, 1, T_resp)
        else:
            B, _, T_resp = resp_1d.shape               # (B, K, T_resp) dual_radar
            x = resp_1d
        with torch.cuda.amp.autocast(enabled=False):
            x = self.bn1(self.conv1(x.float()))        # (B, hidden, T_resp) fp32
        # ★ motion-conditioned FiLM (identity-init 면 γ=β=0 → 무변화). conv1 특징을 운동조건 변조.
        if cond_film is not None:
            gamma, beta = cond_film
            x = x * (1.0 + gamma.float().unsqueeze(-1)) + beta.float().unsqueeze(-1)
        # snn_T repeat → (snn_T, B, hidden, T_resp)
        xr = x.unsqueeze(0).repeat(self.snn_T, 1, 1, 1)
        s1 = self.lif1(xr)                             # (snn_T, B, hidden, T_resp) spike

        # BPM: hidden feature spike 의 시간평균 + T평균 → (B, hidden) → scalar
        bpm_feat = s1.mean(0).mean(-1)                 # (B, hidden)
        # fp32 (AMP): v1 raw-BPM MSE(GT≈21) 는 fp16 에서 bias grad overflow. v2 z-score 면
        #   무해하나 v1 호환 위해 BPM head 도 fp32 강제.
        with torch.cuda.amp.autocast(enabled=False):
            pred_bpm = self.bpm_head(bpm_feat.float()).squeeze(-1)  # (B,)

        # 2nd conv on per-T spike (flatten snn_T into batch for conv/bn)
        s1_flat = s1.flatten(0, 1)                     # (snn_T*B, hidden, T_resp)
        with torch.cuda.amp.autocast(enabled=False):
            y = self.bn2(self.conv2(s1_flat.float()))  # (snn_T*B, 1, T_resp) fp32
        y = y.reshape(self.snn_T, B, 1, T_resp)
        s2 = self.lif2(y)                              # (snn_T, B, 1, T_resp) spike
        spike_train = s2.mean(0).squeeze(1)            # (B, T_resp) soft spike rate ∈[0,1]

        return {"spike_train": spike_train, "pred_bpm": pred_bpm}


class Head3ANN(nn.Module):
    """
    ★ E1 결정적 격리 대조군 (reports/plans/snn_timeseries_suitability.md §4 E1).
    SNN Head3 와 **동등 용량**의 순수 ANN 버전: LIF→GELU, spike→continuous, snn_T 제거.
    "SNN/spike 인코딩이 호흡 실패의 범인인가" yes/no 판정용.

    SNN Head3 와의 1:1 대응 (용량 동일, 뉴런/spike 만 차이):
      conv1(1→hidden,k5) → bn1 → GELU          (SNN: conv1→bn1→LIF, snn_T repeat 제거)
      conv2(hidden→1,k5) → bn2 → (raw)         (SNN: conv2→bn2→LIF)
      bpm_head: Linear(hidden→hidden)→GELU→Linear(hidden→1)  (SNN 와 동일 모듈)
    spike 인코딩 단계(SpikeEncoder1D) 와 LIF·surrogate 는 **전부 미경유**.

    출력 키/형태는 SNN Head3 와 동일(backward-compat·손실/평가 호환):
      spike_train : (B, T_resp)  — 내용은 continuous(spike 아님), 이름만 유지.
      pred_bpm    : (B,)
    """

    def __init__(self, hidden: int = 16, snn_T: int = 4, backend: str = "torch", tau: float = 2.0,
                 input_is_spike: bool = False, bpm_bias_init: float = 0.0, in_channels: int = 1):
        # snn_T/backend/tau/input_is_spike 는 시그니처 호환용(미사용) — 호출부 동일 유지.
        super().__init__()
        self.in_channels = in_channels
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.act1 = nn.GELU()                          # LIF1 대체(continuous)

        self.conv2 = nn.Conv1d(hidden, 1, kernel_size=5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(1)
        # act2 없음: SNN 의 lif2(soft spike∈[0,1] 평균) 대응 → 출력은 raw continuous.
        #   corr 손실은 scale·shift 불변이라 활성 불요. 출력 범위 제약 안 둠(ANN 자유도).

        self.bpm_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        with torch.no_grad():
            self.bpm_head[-1].bias.fill_(bpm_bias_init)

    def forward(self, resp_1d: torch.Tensor, cond_film=None) -> dict:
        # resp_1d: (B, T_resp) 또는 (B, K, T_resp). continuous(ANN 경로 spike 우회). cond_film: FiLM.
        if resp_1d.dim() == 2:
            B, T_resp = resp_1d.shape
            x = resp_1d.unsqueeze(1)                    # (B, 1, T_resp)
        else:
            B, _, T_resp = resp_1d.shape
            x = resp_1d                                 # (B, K, T_resp) dual_radar
        # SNN Head3 와 동일하게 입력 conv/BN 은 fp32 강제(작은 호흡 신호 underflow 방지, AMP 호환).
        with torch.cuda.amp.autocast(enabled=False):
            h = self.act1(self.bn1(self.conv1(x.float())))  # (B, hidden, T_resp) fp32
        # ★ motion-conditioned FiLM (identity-init 면 γ=β=0 → 무변화).
        if cond_film is not None:
            gamma, beta = cond_film
            h = h * (1.0 + gamma.float().unsqueeze(-1)) + beta.float().unsqueeze(-1)

        # BPM: hidden feature 시간평균 → (B, hidden) → scalar (SNN 의 s1.mean(0).mean(-1) 대응).
        bpm_feat = h.mean(-1)                           # (B, hidden)
        with torch.cuda.amp.autocast(enabled=False):
            pred_bpm = self.bpm_head(bpm_feat.float()).squeeze(-1)  # (B,)

        with torch.cuda.amp.autocast(enabled=False):
            y = self.bn2(self.conv2(h))                 # (B, 1, T_resp) fp32
        resp_out = y.squeeze(1)                         # (B, T_resp) continuous

        # 키는 "spike_train" 유지(손실/평가 호환). 내용은 continuous.
        return {"spike_train": resp_out, "pred_bpm": pred_bpm}
