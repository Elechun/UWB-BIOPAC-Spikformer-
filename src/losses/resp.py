"""
L_resp — 호흡 특징 손실 (미분가능 surrogate).
계약: ARCHITECTURE §3 / §3-1, §5 열린항목.

v1 기본 = 위상불변 corr 손실 (1 - |corr(pred, gt)|) + λ·BPM_MSE(pred_bpm, rr_bio).
  - 위상/부호 무관 (EDA: flip ~50%, com-tv 역위상 36%) → |corr| 사용.
  - 파형 MSE 아님 (위상 모호성). pred=soft spike train (B,T_resp), gt=threshold spike (B,L_resp).
  - 길이 다르면 (T_resp vs L_resp) gt 를 pred 길이로 1D interpolate 정렬.

ablation 훅(config resp_method):
  - "corr"       : v1 기본 (구현).
  - "van_rossum" : spike train 거리 (구현 — 지수커널 컨볼루션 후 L2).
  - "soft_dtw"   : 스텁 (NotImplementedError; 후속). corr 로 폴백 옵션 가능.

BPM 회귀: pred_bpm (B,) vs rr_bio (B,) MSE. R3: 전역 rr_bio 스칼라만 신뢰.

imputation_mask: 둘 다 저SNR 샘플은 resp 손실에서 down-weight (가중 0.0~1.0, 기본 0).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _resize_to(pred_len: int, gt: torch.Tensor) -> torch.Tensor:
    """gt (B, L_gt) → (B, pred_len) 1D 선형 보간."""
    if gt.shape[-1] == pred_len:
        return gt
    gt2 = gt.unsqueeze(1)  # (B,1,L_gt)
    out = F.interpolate(gt2, size=pred_len, mode="linear", align_corners=False)
    return out.squeeze(1)  # (B, pred_len)


def phase_invariant_corr_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """1 - |corr(pred,gt)| per-sample 평균. pred/gt: (B, T) 같은 길이."""
    p = pred - pred.mean(-1, keepdim=True)
    g = gt - gt.mean(-1, keepdim=True)
    pn = p / (p.norm(dim=-1, keepdim=True) + 1e-8)
    gn = g / (g.norm(dim=-1, keepdim=True) + 1e-8)
    corr = (pn * gn).sum(-1)             # (B,) ∈[-1,1]
    return 1.0 - corr.abs()              # (B,)


def _van_rossum_kernel(T: int, tau: float, device) -> torch.Tensor:
    """단측 지수 커널 (van Rossum). 길이 = min(T, 6*tau 정수)."""
    klen = max(1, min(T, int(6 * tau)))
    t = torch.arange(klen, dtype=torch.float32, device=device)
    k = torch.exp(-t / tau)
    k = k / (k.sum() + 1e-8)
    return k


def van_rossum_loss(pred: torch.Tensor, gt: torch.Tensor, tau: float = 5.0) -> torch.Tensor:
    """
    van Rossum spike-train 거리. pred/gt: (B,T) spike(0~1). 지수커널 컨볼루션 후 L2.
    위상 모호성: spike 도메인이라 corr 보다 위상 민감 → v1 기본은 corr, 이건 ablation(A).
    """
    B, T = pred.shape
    k = _van_rossum_kernel(T, tau, pred.device).view(1, 1, -1)
    pad = k.shape[-1] - 1
    pc = F.conv1d(pred.unsqueeze(1), k, padding=pad)[..., :T].squeeze(1)
    gc = F.conv1d(gt.unsqueeze(1), k, padding=pad)[..., :T].squeeze(1)
    return ((pc - gc) ** 2).mean(-1)     # (B,)


def L_resp(resp_spike: torch.Tensor, resp_gt: torch.Tensor,
           pred_bpm: torch.Tensor, rr_bio: torch.Tensor,
           method: str = "corr", lambda_bpm: float = 0.1,
           van_rossum_tau: float = 5.0,
           imputation_mask: torch.Tensor = None) -> torch.Tensor:
    """
    호흡 손실 스칼라.
    Args:
        resp_spike : (B,T_resp) soft spike (Head3 출력).
        resp_gt    : (B,L_resp) threshold spike (데이터 인코딩됨).
        pred_bpm   : (B,)  BPM 회귀.
        rr_bio     : (B,)  전역 BPM GT.
        method     : corr | van_rossum | soft_dtw.
        imputation_mask : (B,) bool. True 샘플은 resp 항 가중 0 (저SNR down-weight).
    """
    gt = _resize_to(resp_spike.shape[-1], resp_gt)        # (B,T_resp)

    if method == "corr":
        per_sample = phase_invariant_corr_loss(resp_spike, gt)
    elif method == "van_rossum":
        per_sample = van_rossum_loss(resp_spike, gt, tau=van_rossum_tau)
    elif method == "soft_dtw":
        raise NotImplementedError("soft_dtw 는 후속 ablation 스텁 (§5). corr/van_rossum 사용.")
    else:
        raise ValueError(f"bad resp_method {method}")

    # imputation: 저SNR 샘플 resp 항 제외 (가중 0).
    if imputation_mask is not None:
        w = (~imputation_mask).float()                    # 유효=1, 저SNR=0
        denom = w.sum().clamp_min(1.0)
        resp_term = (per_sample * w).sum() / denom
    else:
        resp_term = per_sample.mean()

    bpm_term = F.mse_loss(pred_bpm, rr_bio)
    return resp_term + lambda_bpm * bpm_term
