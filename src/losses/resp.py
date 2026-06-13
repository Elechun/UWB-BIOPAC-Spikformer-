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


def _safe_norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False,
               eps: float = 1e-8) -> torch.Tensor:
    """수치안정 L2 norm: sqrt(Σx² + eps²).

    ★ FIX (NaN, 2026-06-06): torch.Tensor.norm() 은 입력이 정확히 0-벡터일 때 backward 가
      x/‖x‖ = 0/0 = NaN/Inf 을 만든다(constant/dead 신호에서 발생). `+1e-8` 을 norm **밖**에
      더하는 기존 패턴은 forward 값만 보호할 뿐 sqrt(0) 의 무한 gradient 를 못 막는다.
      eps² 를 sqrt **안**에 더하면 sqrt 가 0 을 받지 않아 backward 가 항상 유한하다.
    """
    return torch.sqrt((x * x).sum(dim=dim, keepdim=keepdim) + eps * eps)


def _resize_to(pred_len: int, gt: torch.Tensor) -> torch.Tensor:
    """gt (B, L_gt) → (B, pred_len) 1D 선형 보간."""
    if gt.shape[-1] == pred_len:
        return gt
    gt2 = gt.unsqueeze(1)  # (B,1,L_gt)
    out = F.interpolate(gt2, size=pred_len, mode="linear", align_corners=False)
    return out.squeeze(1)  # (B, pred_len)


def phase_invariant_corr_loss(pred: torch.Tensor, gt: torch.Tensor,
                              mask: torch.Tensor = None) -> torch.Tensor:
    """1 - |corr(pred,gt)| per-sample. pred/gt: (B, T) 같은 길이.

    mask (B,T) bool|float 주어지면 유효 프레임만으로 corr 계산(v2.1 concat pad chunk 제외).
      마스크 가중 zero-mean·정규화 → pad 프레임이 corr 를 오염 안 함.
    """
    if mask is None:
        p = pred - pred.mean(-1, keepdim=True)
        g = gt - gt.mean(-1, keepdim=True)
        pn = p / _safe_norm(p, dim=-1, keepdim=True)   # constant 신호여도 backward 유한
        gn = g / _safe_norm(g, dim=-1, keepdim=True)
        corr = (pn * gn).sum(-1)             # (B,) ∈[-1,1]
        return 1.0 - corr.abs()             # (B,)
    m = mask.float()                         # (B,T)
    cnt = m.sum(-1, keepdim=True).clamp_min(1.0)
    p = (pred - (pred * m).sum(-1, keepdim=True) / cnt) * m   # pad 프레임 0
    g = (gt - (gt * m).sum(-1, keepdim=True) / cnt) * m
    pn = p / _safe_norm(p, dim=-1, keepdim=True)
    gn = g / _safe_norm(g, dim=-1, keepdim=True)
    corr = (pn * gn).sum(-1)                 # (B,)
    return 1.0 - corr.abs()                 # (B,)


def L_freq(pred: torch.Tensor, gt: torch.Tensor,
           frame_rate: float = 17.0, band_lo: float = 0.1, band_hi: float = 0.6,
           mask: torch.Tensor = None, n_fft: int = None,
           mode: str = "mse") -> torch.Tensor:
    """호흡대역 스펙트럼 매칭 손실 (★ L_freq, v2.1 진단 처방).

    동기(reports/analysis/v21_resp_feature_eval.md): 위상불변 corr(1-|corr|)이 주파수를
      직접 안 벌해 모델이 GT보다 빠른 진동으로 |corr|만 최적화 → BPM/ZCR/peak-interval
      추적 corr≈0, pred 호흡간격(1.2~1.4s)≪GT(2.75~2.85s). 주파수 분포를 GT에 맞춰 리듬 교정.

    절차: pred/gt (B,T) 동일 격자 → (mask 인지) zero-mean 후 rfft(n=n_fft) → power |.|²
      → 호흡대역 [band_lo, band_hi]Hz bin 선택 → band 내 합=1 정규화(분포화)
      → mse: mean_b((P_pred − P_gt)²)  또는  cos: mean_b(1 − cos(P_pred, P_gt)).
      너무 빠른 진동 → 파워가 GT와 다른 bin → 큰 벌점. torch.fft.rfft autograd 미분가능.

    AMP fp32 가드: rfft 는 fp32 가 안정적 → 내부에서 float()로 캐스팅 후 계산.
    mask 인지: concat pad chunk 프레임 제외 — masked(0) 신호로 FFT(zero-pad 효과와 동일,
      band 분포 비교라 valid 부분이 지배). mask 합=0 인 샘플은 0 손실(per-sample mask).

    Args:
        pred/gt   : (B,T) 같은 길이(resp_spike / concat·resize GT).
        frame_rate: 프레임율(Hz). 단일 chunk·concat 모두 17Hz 격자.
        band_lo/hi: 호흡대역(Hz). 0.1~0.6Hz ≈ 6~36 BPM.
        mask      : (B,T) bool|float. None 이면 전 프레임 사용.
        n_fft     : rfft 길이(zero-pad 해상도↑). None → T. T 보다 크면 권장(저주파 해상도).
        mode      : "mse" | "cos".
    반환: 스칼라.
    """
    B, T = pred.shape
    n = int(n_fft) if n_fft is not None else T
    n = max(n, T)
    # AMP fp32 가드 (rfft 안정성).
    p = pred.float()
    g = gt.float()
    if mask is not None:
        m = mask.float()
        cnt = m.sum(-1, keepdim=True).clamp_min(1.0)
        # masked zero-mean (pad 프레임은 0 → FFT 에서 zero-pad 처럼 동작).
        p = (p - (p * m).sum(-1, keepdim=True) / cnt) * m
        g = (g - (g * m).sum(-1, keepdim=True) / cnt) * m
        valid = (m.sum(-1) > 0).float()                       # (B,) 전부 pad → 제외
    else:
        p = p - p.mean(-1, keepdim=True)
        g = g - g.mean(-1, keepdim=True)
        valid = torch.ones(B, device=pred.device)

    Pp = torch.fft.rfft(p, n=n, dim=-1).abs() ** 2            # (B, n//2+1)
    Pg = torch.fft.rfft(g, n=n, dim=-1).abs() ** 2

    freqs = torch.fft.rfftfreq(n, d=1.0 / frame_rate).to(pred.device)  # (n//2+1,)
    band = (freqs >= band_lo) & (freqs <= band_hi)
    if band.sum() == 0:
        # 대역이 비면(해상도 부족) — 최소 1 bin 보장(최근접).
        band = torch.zeros_like(band)
        band[int(torch.argmin((freqs - 0.5 * (band_lo + band_hi)).abs()))] = True

    Pp = Pp[:, band]                                          # (B, K)
    Pg = Pg[:, band]
    # band 내 합=1 분포화.
    Pp = Pp / (Pp.sum(-1, keepdim=True) + 1e-8)
    Pg = Pg / (Pg.sum(-1, keepdim=True) + 1e-8)

    if mode == "cos":
        cos = (Pp * Pg).sum(-1) / (_safe_norm(Pp, dim=-1) * _safe_norm(Pg, dim=-1) + 1e-8)
        per_sample = 1.0 - cos                                # (B,)
    else:  # mse (기본): 분포 차이
        per_sample = ((Pp - Pg) ** 2).mean(-1)               # (B,)

    denom = valid.sum().clamp_min(1.0)
    return (per_sample * valid).sum() / denom


def _f_hat(x: torch.Tensor, frame_rate: float = 17.0,
           band_lo: float = 0.1, band_hi: float = 0.6,
           n_fft: int = None, mask: torch.Tensor = None,
           temp: float = 0.1):
    """★ per-window dominant frequency soft-argmax (Hz, 미분가능). 공유 헬퍼.

    L_domfreq / L_ratecorr 가 동일 f_hat 정의를 쓰도록 분리(중복 금지). per-window 스칼라
    f_hat 와 valid 마스크를 함께 반환해, domfreq(L2 회귀)·ratecorr(Pearson) 둘 다 재사용.

    절차(L_domfreq 본문과 동일):
      x (B,T) → (mask 인지) masked zero-mean → rfft(n=n_fft) power → band bin →
      soft-argmax(band 평균파워로 절대스케일 무관화 후 temp softmax) → f_hat (B,) Hz.

    Args:
        x         : (B,T) 신호(resp_spike 또는 concat·resize GT).
        frame_rate: 프레임율(Hz). uwb concat 17Hz.
        band_lo/hi: 호흡대역(Hz).
        n_fft     : rfft zero-pad 길이. None → T, T 미만이면 T 로 클램프.
        mask      : (B,T) bool|float. concat pad chunk 제외.
        temp      : soft-argmax 온도(정규화 파워 기준).
    반환: (f_hat (B,) Hz, valid (B,) float). valid=유효 윈도우(전부 pad 면 0).
    """
    B, T = x.shape
    n = int(n_fft) if n_fft is not None else T
    n = max(n, T)
    p = x.float()                                            # AMP fp32 가드(rfft 안정).
    if mask is not None:
        m = mask.float()
        cnt = m.sum(-1, keepdim=True).clamp_min(1.0)
        p = (p - (p * m).sum(-1, keepdim=True) / cnt) * m    # masked zero-mean, pad→0
        valid = (m.sum(-1) > 0).float()                      # (B,)
    else:
        p = p - p.mean(-1, keepdim=True)
        valid = torch.ones(B, device=x.device)

    P = torch.fft.rfft(p, n=n, dim=-1).abs() ** 2           # (B, n//2+1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / frame_rate).to(x.device)
    band = (freqs >= band_lo) & (freqs <= band_hi)
    if band.sum() == 0:
        band = torch.zeros_like(band)
        band[int(torch.argmin((freqs - 0.5 * (band_lo + band_hi)).abs()))] = True
    fb = freqs[band]                                          # (K,) Hz
    P = P[:, band]                                            # (B, K)

    scale = P.mean(-1, keepdim=True).clamp_min(1e-12)
    logits = P / (scale * temp + 1e-12)                      # (B,K)
    wts = torch.softmax(logits, dim=-1)                      # (B,K)
    f_hat = (wts * fb.unsqueeze(0)).sum(-1)                  # (B,) Hz
    return f_hat, valid


def L_domfreq(pred: torch.Tensor, gt: torch.Tensor,
              frame_rate: float = 17.0, band_lo: float = 0.1, band_hi: float = 0.6,
              n_fft: int = None, mask: torch.Tensor = None,
              temp: float = 0.1, huber: bool = False,
              return_fhat: bool = False):
    """★ H1 — Dominant-frequency soft-argmax 매칭 손실 (resp_loss_redesign §2 H1).

    동기(resp_loss_redesign §0): 위상불변 corr(1-|corr|)는 scale·sign 불변이라 pred 에
      고주파를 더해도 정규화가 흡수해 |corr| 만 미세조정 가능 → 학습 진행 중 pred 가
      GT(호흡간격 2.75s)보다 ~2배 빠르게 진동(1.1~1.3s)하는 구조적 드리프트. corr 를
      주도손실에서 강등하고 *기본 주파수 자체* 를 스칼라로 직접 회귀해 고주파 보상 경로 차단.

    식:
        P = |rfft(x_zeromean, n=n_fft)|^2                 # band 안 K bin
        f_hat(x) = Σ_k softmax(P_k / (temp·mean_k P)) · freq_k   # soft-argmax (Hz, 미분가능)
        L = mean_b( (f_hat(pred) − f_hat(gt))^2 )         # (또는 Huber). per-sample, mask-aware.
      pred 가 GT 보다 2배 빠르면 f_hat 이 2× → 큰 벌점. corr 가 고주파를 보상해도 끌어내림.

    L_freq 와 동일한 rfft·band 마스크·AMP fp32 가드·valid 처리를 재사용하되, band 내부
      분포(합=1) 대신 soft-argmax 스칼라 회귀라는 점이 다르다.

    softmax 안정화: P 를 band 평균파워로 나눠(temp·mean) 절대 스케일 무관하게 만든 뒤 temp 적용.
      temp 작을수록 hard-argmax(한 bin 고착), 크면 평탄. 기본 0.1.

    Args:
        pred/gt   : (B,T) 같은 길이.
        frame_rate: 프레임율(Hz). L_freq 와 동일 격자(uwb concat 17Hz).
        band_lo/hi: 호흡대역(Hz). 0.1~0.6 ≈ 6~36 BPM.
        n_fft     : rfft 길이(zero-pad 해상도↑). None → T. T 미만이면 T 로 클램프.
        mask      : (B,T) bool|float. concat pad chunk 프레임 제외(L_freq 와 동일).
        temp      : soft-argmax 온도(정규화 파워 기준). {0.05,0.1,0.2} 스윕.
        huber     : True 면 SmoothL1(Hz 차이), False(기본) 면 MSE.
        return_fhat: True 면 (loss, f_hat_pred_mean[Hz]) 반환(로깅). False → loss 스칼라.
    반환: 스칼라 (또는 (스칼라, f_hat_pred_mean 스칼라)).
    """
    # ★ f_hat 공유 헬퍼 사용(L_ratecorr 와 동일 정의, 중복 금지).
    fhat_p, valid = _f_hat(pred, frame_rate=frame_rate, band_lo=band_lo,
                           band_hi=band_hi, n_fft=n_fft, mask=mask, temp=temp)
    fhat_g, _ = _f_hat(gt, frame_rate=frame_rate, band_lo=band_lo,
                       band_hi=band_hi, n_fft=n_fft, mask=mask, temp=temp)

    if huber:
        per_sample = F.smooth_l1_loss(fhat_p, fhat_g, reduction="none")  # (B,)
    else:
        per_sample = (fhat_p - fhat_g) ** 2                  # (B,)

    denom = valid.sum().clamp_min(1.0)
    loss = (per_sample * valid).sum() / denom
    if return_fhat:
        fhat_pred_mean = (fhat_p * valid).sum() / denom      # Hz, valid 평균
        return loss, fhat_pred_mean
    return loss


def L_ratecorr(pred: torch.Tensor, gt: torch.Tensor,
               frame_rate: float = 17.0, band_lo: float = 0.1, band_hi: float = 0.6,
               n_fft: int = None, mask: torch.Tensor = None,
               temp: float = 0.1, return_fhat: bool = False):
    """★ H1' — per-window dominant-freq Pearson 상관 손실 (rate tracking 직접 보상).

    동기(reports/analysis/h1_perwindow_diag.md, 가설①' 확정): L_domfreq 는 배치 *평균*
      f_hat 을 GT 에 맞추지만(per-sample L2) per-window *순위/추적* 신호를 못 흘려 pred f_hat
      이 변동은 하나 GT 와 무동기(corr −0.06). 배치 내 윈도우별 f_hat 의 Pearson 상관을 직접
      최대화해 "어느 윈도우가 빠르고 어느 윈도우가 느린지"를 GT 순서대로 정렬.

    식:
        fp = f_hat(pred)  (Bvalid,)   # 유효 윈도우만 (mask)
        fg = f_hat(gt)    (Bvalid,)
        r  = pearson(fp, fg)          # zero-mean → 정규화 내적, eps 안전
        L_ratecorr = 1 - r            # 완전동기 r=1→0, 무상관 0→1, 역 -1→2.

    ★ batch 상관: detach 없음(grad 흘려야 함). 표본 = 유효 윈도우 수. batch_size 8 이면
      표본 ≤8 라 상관이 noisy → 큰 effective batch(가능하면 ≥16) 권고. 유효 표본 <2 면
      상관 미정의 → 손실 0(grad 0) 반환(backward-compat·NaN 방지).

    f_hat 은 _f_hat 공유 헬퍼(L_domfreq 와 동일 정의).

    Args:
        pred/gt   : (B,T) 같은 길이.
        frame_rate/band_lo/hi/n_fft/temp : _f_hat 와 동일(L_domfreq 와 공유).
        mask      : (B,T) bool|float. concat pad chunk 제외(유효 윈도우만 상관).
        return_fhat: True 면 (loss, f_hat_pred_mean[Hz]) 반환.
    반환: 스칼라 (또는 (스칼라, f_hat_pred_mean)).
    """
    fp, valid = _f_hat(pred, frame_rate=frame_rate, band_lo=band_lo,
                       band_hi=band_hi, n_fft=n_fft, mask=mask, temp=temp)
    fg, _ = _f_hat(gt, frame_rate=frame_rate, band_lo=band_lo,
                   band_hi=band_hi, n_fft=n_fft, mask=mask, temp=temp)

    vmask = valid > 0
    n_valid = int(vmask.sum().item())
    if n_valid < 2:
        # 상관 미정의 → 0 손실(grad 0). NaN·noise 방지.
        loss = torch.zeros((), device=pred.device)
        if return_fhat:
            denom = valid.sum().clamp_min(1.0)
            return loss, (fp * valid).sum() / denom
        return loss

    fpv = fp[vmask]                                          # (Bvalid,)
    fgv = fg[vmask]
    pc = fpv - fpv.mean()
    gc = fgv - fgv.mean()
    # ★ FIX (NaN, 2026-06-06): 배치 내 f_hat 분산≈0(전 윈도우 동일 freq, B=8 noisy)일 때
    #   pc.norm()→0 의 backward 가 0/0=NaN. eps-inside-sqrt(_safe_norm)로 유한 보장.
    #   분모에도 eps 한 번 더(이중 가드). 손실 의미 불변(정상 분산 시 r 그대로).
    r = (pc * gc).sum() / (_safe_norm(pc) * _safe_norm(gc) + 1e-8)     # ∈[-1,1]
    loss = 1.0 - r
    if return_fhat:
        denom = valid.sum().clamp_min(1.0)
        return loss, (fp * valid).sum() / denom
    return loss


def soft_zcr(x: torch.Tensor, k: float = 10.0,
             mask: torch.Tensor = None) -> torch.Tensor:
    """미분가능 zero-crossing rate (per-window). x (B,T) → (B,) ∈[0,1].

    식(tanh soft-sign):
        x̂ = (x − mean) / rms                    # per-window zero-mean·RMS 정규화(스케일 불변)
        s = tanh(k · x̂)                         # 부드러운 부호 ∈[-1,1] (k 클수록 hard-sign)
        zcr_soft = mean_t 0.5·|s_t − s_{t+1}|   # 부호 바뀌면 |Δs|≈2 → 0.5·2=1 카운트, 동부호≈0.

    ★ 단순 sigmoid(-k·x_t·x_{t+1}) 대신 tanh soft-sign 차분을 쓴다: 영교차 지점은 product 가
      tiny(한 값이 0 근처)라 sigmoid 가 0.5 로 포화해 "절반만" 카운트하고, 비교차(near-extrema)
      도 베이스라인 누설이 커서 주파수 변별이 망가진다(검증으로 확인). soft-sign 차분은
      zcr_soft ≈ hard ZCR rate(2f/fr) 로 수렴하고 2배 빠른 신호가 ~2배로 분리된다.
    RMS 정규화로 진폭 불변(저진폭 호흡 1D 도 동일 거동).

    mask (B,T): 유효 프레임만. 인접쌍 (t,t+1) 둘 다 유효일 때만 카운트(pad 경계 제외).
      유효 인접쌍 0 인 샘플은 0 반환.
    """
    p = x.float()
    # ★ FIX (NaN, 2026-06-06): rms 가 sqrt().clamp_min(1e-6) 였는데, 상수/dead 신호(rms=0,
    #   예: resp_spike 가 valid 윈도우서 전부 0/1 → meansq=0) 에서 **sqrt(0) 의 backward 가
    #   1/(2√0)=Inf** → 상위 param grad 전체 오염(실측: e5 ep8 NaN 의 근본원인). clamp_min 은
    #   sqrt **뒤** 라 forward 값만 막고 무한 gradient 는 못 막는다. eps² 를 sqrt **안** 에
    #   더해(rms_eps²=1e-12) sqrt 가 0 을 안 받게 한다(backward 항상 유한, 손실 의미 불변).
    rms_eps2 = 1e-12
    if mask is not None:
        m = mask.float()
        cnt = m.sum(-1, keepdim=True).clamp_min(1.0)
        p = (p - (p * m).sum(-1, keepdim=True) / cnt) * m   # masked zero-mean
        rms = ((p ** 2 * m).sum(-1, keepdim=True) / cnt + rms_eps2).sqrt()
        pair = m[:, :-1] * m[:, 1:]                          # (B,T-1) 둘 다 유효
    else:
        p = p - p.mean(-1, keepdim=True)
        rms = ((p ** 2).mean(-1, keepdim=True) + rms_eps2).sqrt()
        pair = torch.ones_like(p[:, :-1])
    s = torch.tanh(k * p / rms)                              # soft sign ∈[-1,1]
    cross = 0.5 * (s[:, :-1] - s[:, 1:]).abs()              # (B,T-1) 부호변화 ~1
    denom = pair.sum(-1).clamp_min(1.0)                      # (B,)
    return (cross * pair).sum(-1) / denom                    # (B,)


def L_zcr(pred: torch.Tensor, gt: torch.Tensor, k: float = 10.0,
          mask: torch.Tensor = None) -> torch.Tensor:
    """★ soft-ZCR 직접 타깃 손실 (ZCR 오차 직접↓). per-window, mask-aware.

    L_zcr = mean_window( (zcr_soft(pred) - zcr_soft(gt))^2 ).
      pred·gt 둘 다 동일 soft-ZCR(zero-mean 후) → 영교차 빈도(=리듬) 직접 일치 보상.
    전부 pad 인 샘플(유효 인접쌍 0)은 제외.

    Args:
        pred/gt : (B,T) 같은 길이.
        k       : soft-ZCR 기울기(sigmoid). 클수록 hard. 기본 10.
        mask    : (B,T) bool|float. concat pad chunk 제외.
    반환: 스칼라.
    """
    zp = soft_zcr(pred, k=k, mask=mask)                      # (B,)
    zg = soft_zcr(gt, k=k, mask=mask)
    per_sample = (zp - zg) ** 2                              # (B,)
    if mask is not None:
        valid = (mask.float().sum(-1) > 1).float()          # 인접쌍 ≥1 필요
        denom = valid.sum().clamp_min(1.0)
        return (per_sample * valid).sum() / denom
    return per_sample.mean()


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


def L_band(mu_com: torch.Tensor, target_com: torch.Tensor,
           mu_tv: torch.Tensor, target_tv: torch.Tensor,
           n_bins: int = 361,
           conc_com: torch.Tensor = None, conc_tv: torch.Tensor = None,
           w_com: torch.Tensor = None, wtarget_com: torch.Tensor = None,
           w_tv: torch.Tensor = None, wtarget_tv: torch.Tensor = None,
           lambda_w: float = 0.0) -> torch.Tensor:
    """
    μ(+w) auxiliary anchor 손실 (★ v2 라운드2/3 핵심, §3-2).

    band μ(학습, grad) 를 resp_bins 의 호흡대역 energy-centroid bin(detached target)으로 직접
    지도. 라운드1서 μ 가 전역평균으로 붕괴해 zone별 호흡 bin(아치)을 못 추적한 것을 해결.

        L_band = mean( (μ_com − target_com)² + (μ_tv − target_tv)² ) / n_bins²
                 + λ_w · mean( (w_com − wtarget_com)² + (w_tv − wtarget_tv)² ) / n_bins²

    ★ v2-r3: w 도 anchor. wtarget = centroid 주변 energy spread(±1σ, bin). λ_w 작게(예 0.1).
      μ 와 동일 n_bins² 정규화라 가중 직접 비교 가능. λ_w=0 → 라운드2 동작(μ 만 지도).

    Args:
        mu_com/tv     : (B,) 학습되는 band 중심 bin (grad 흐름).
        target_com/tv : (B,) detached energy-centroid bin (AdaptiveBinBand 제공). [0, n_bins-1].
        n_bins        : bin 수(361). (n_bins)² 로 정규화해 손실 스케일 ~O(1) 이하.
        conc_com/tv   : (B,) energy 집중도 ∈[0,1]. 주어지면 per-sample 가중(평평한 무신호
                        윈도우는 centroid 가 부정확 → down-weight). detached.
        w_com/tv      : (B,) 학습되는 band 폭 (grad). None 이면 w 항 생략.
        wtarget_com/tv: (B,) detached energy-spread 타깃.
        lambda_w      : w 항 가중. 0 이면 μ 만(라운드2).
    반환: 스칼라.
    """
    norm = float(n_bins) ** 2
    d_com = (mu_com - target_com) ** 2 / norm            # (B,)
    d_tv = (mu_tv - target_tv) ** 2 / norm               # (B,)
    has_w = (lambda_w > 0 and w_com is not None and wtarget_com is not None
             and w_tv is not None and wtarget_tv is not None)
    if has_w:
        dw_com = (w_com - wtarget_com.detach()) ** 2 / norm   # (B,)
        dw_tv = (w_tv - wtarget_tv.detach()) ** 2 / norm
    if conc_com is not None and conc_tv is not None:
        wc = conc_com.detach()
        wt = conc_tv.detach()
        denom = (wc + wt).sum().clamp_min(1e-6)
        mu_term = (d_com * wc + d_tv * wt).sum() / denom
        if has_w:
            w_term = (dw_com * wc + dw_tv * wt).sum() / denom
            return mu_term + lambda_w * w_term
        return mu_term
    mu_term = 0.5 * (d_com + d_tv).mean()
    if has_w:
        w_term = 0.5 * (dw_com + dw_tv).mean()
        return mu_term + lambda_w * w_term
    return mu_term


def L_resp(resp_spike: torch.Tensor, resp_gt: torch.Tensor,
           pred_bpm: torch.Tensor, rr_bio: torch.Tensor,
           method: str = "corr", lambda_bpm: float = 0.1,
           van_rossum_tau: float = 5.0,
           imputation_mask: torch.Tensor = None,
           bpm_norm_mean: float = None, bpm_norm_std: float = None,
           lambda_freq: float = 0.0, frame_rate: float = 17.0,
           freq_band_lo: float = 0.1, freq_band_hi: float = 0.6,
           freq_n_fft: int = None, freq_mode: str = "mse",
           lambda_domfreq: float = 0.0, domfreq_temp: float = 0.1,
           lambda_corr: float = 1.0,
           lambda_ratecorr: float = 0.0, lambda_zcr: float = 0.0,
           zcr_k: float = 10.0,
           return_parts: bool = False):
    """
    호흡 손실 스칼라.
    Args:
        resp_spike : (B,T_resp) soft spike (Head3 출력).
        resp_gt    : (B,L_resp) threshold spike (데이터 인코딩됨).
        pred_bpm   : (B,)  BPM 회귀 (정규화 사용 시 pred 는 z-space 출력으로 학습).
        rr_bio     : (B,)  전역 BPM GT (raw).
        method     : corr | van_rossum | soft_dtw.
        imputation_mask : (B,) bool. True 샘플은 resp 항 가중 0 (저SNR down-weight).
        bpm_norm_mean/std : v2 처방(§3-2). 주어지면 rr_bio 를 z-score 정규화 후 MSE
            (상수해 손실바닥 제거). pred_bpm 은 z-space 로 학습(Head3 bias_init=0 정합).
            None 이면 v1 raw MSE.
        lambda_freq : ★ L_freq(호흡대역 스펙트럼 매칭) 가중. 0 → 비활성(기존 동작 보존).
        freq_*      : L_freq 하이퍼(frame_rate/band/n_fft/mode). frame_rate=17Hz 기준.
        lambda_domfreq/domfreq_temp/lambda_corr : ★ H1. 단, 단일-chunk(3초) 경로는 f0
            미정의 → L_domfreq 는 항상 skip(0). corr 만 lambda_corr 로 가중(기본 1.0=기존동작).
        return_parts: True 면 (total, parts_dict) 반환. False → total 스칼라.
            parts_dict = {l_freq, l_domfreq, f_hat_pred}(스칼라 텐서). f_hat_pred=Hz.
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

    # BPM 회귀: v2 면 rr_bio z-score 정규화 후 MSE (상수해 붕괴 방지, §3-2).
    if bpm_norm_mean is not None and bpm_norm_std is not None:
        std = max(float(bpm_norm_std), 1e-6)
        rr_target = (rr_bio - bpm_norm_mean) / std
    else:
        rr_target = rr_bio
    bpm_term = F.mse_loss(pred_bpm, rr_target)

    # ★ L_freq: 호흡대역 스펙트럼 매칭(주파수/리듬 항). lambda_freq=0 → skip(회귀 보존).
    if lambda_freq > 0:
        l_freq = L_freq(resp_spike, gt, frame_rate=frame_rate,
                        band_lo=freq_band_lo, band_hi=freq_band_hi,
                        mask=None, n_fft=freq_n_fft, mode=freq_mode)
    else:
        l_freq = torch.zeros((), device=resp_spike.device)

    # ★ H1 L_domfreq / L_ratecorr / L_zcr: 단일-chunk(3초) 는 f0·리듬특징 미정의 →
    #   항상 skip(resp_loss_redesign §2, h1_perwindow_diag). concat 경로에서만 효과.
    l_domfreq = torch.zeros((), device=resp_spike.device)
    f_hat_pred = torch.zeros((), device=resp_spike.device)
    l_ratecorr = torch.zeros((), device=resp_spike.device)
    l_zcr = torch.zeros((), device=resp_spike.device)

    # corr(또는 van_rossum) 본체를 lambda_corr 로 가중(기본 1.0 → 기존 동작 보존).
    total = (lambda_corr * resp_term + lambda_bpm * bpm_term + lambda_freq * l_freq
             + lambda_domfreq * l_domfreq)
    if return_parts:
        return total, {"l_freq": l_freq, "l_domfreq": l_domfreq, "f_hat_pred": f_hat_pred,
                       "l_ratecorr": l_ratecorr, "l_zcr": l_zcr}
    return total


def _concat_gt(resp_gt_seq: torch.Tensor, frame_per_chunk: int) -> torch.Tensor:
    """resp_gt_seq (B,L,L_resp) → 시간순 concat GT (B, L*frame_per_chunk).

    각 chunk 의 GT segment(750)를 chunk별로 frame_per_chunk(=51) 로 resize 후 시간순 concat.
    pred 의 chunk별 추출(F=51)과 프레임 정렬. (chunk 내부 resize → 경계 정렬 일관.)
    """
    B, L, Lr = resp_gt_seq.shape
    chunks = []
    for l in range(L):
        chunks.append(_resize_to(frame_per_chunk, resp_gt_seq[:, l]))  # (B,F)
    return torch.cat(chunks, dim=-1)                                   # (B,L*F)


def L_resp_concat(resp_spike: torch.Tensor, resp_gt_seq: torch.Tensor,
                  pred_bpm: torch.Tensor, rr_bio: torch.Tensor,
                  frame_mask_concat: torch.Tensor = None,
                  method: str = "corr", lambda_bpm: float = 0.1,
                  van_rossum_tau: float = 5.0,
                  imputation_mask: torch.Tensor = None,
                  bpm_norm_mean: float = None, bpm_norm_std: float = None,
                  lambda_freq: float = 0.0, frame_rate: float = 17.0,
                  freq_band_lo: float = 0.1, freq_band_hi: float = 0.6,
                  freq_n_fft: int = None, freq_mode: str = "mse",
                  lambda_domfreq: float = 0.0, domfreq_temp: float = 0.1,
                  lambda_corr: float = 1.0,
                  lambda_ratecorr: float = 0.0, lambda_zcr: float = 0.0,
                  zcr_k: float = 10.0,
                  return_parts: bool = False):
    """v2.1 longer-context 호흡 손실 (concat 신호).

    pred = resp_spike (B, L*F)  (per-chunk 추출 후 시간순 concat → spike).
    GT  = resp_gt_seq (B, L, 750) → 시간순 concat·resize → (B, L*F).
    frame_mask_concat (B, L*F): pad chunk 프레임 제외(corr·BPM 모두 마스크 반영).

    corr 는 위상불변(마스크 가중). BPM 은 concat 신호 기반 전역 rr_bio(z-score) 회귀
      (긴 신호라 BPM 이 의미 — 6/9초면 peak≥2). pad chunk 전체가 무효인 샘플은 resp 항 제외.

    Args:
        resp_spike : (B, L*F) Head3 출력 (concat soft spike).
        resp_gt_seq: (B, L, L_resp) chunk별 GT segment.
        frame_mask_concat : (B, L*F) bool. pad chunk 프레임 False.
        나머지는 L_resp 와 동일.
    """
    B, T_total = resp_spike.shape
    _, L, _ = resp_gt_seq.shape
    assert T_total % L == 0, f"resp_spike T {T_total} 가 L {L} 로 안 나눠짐"
    F_per = T_total // L
    gt = _concat_gt(resp_gt_seq, F_per)                    # (B, L*F)

    if method == "corr":
        per_sample = phase_invariant_corr_loss(resp_spike, gt, mask=frame_mask_concat)
    elif method == "van_rossum":
        # van Rossum: 마스크 프레임 0 처리 후 거리(커널이 경계 누수 약간 있으나 pad=0 라 작음).
        if frame_mask_concat is not None:
            m = frame_mask_concat.float()
            per_sample = van_rossum_loss(resp_spike * m, gt * m, tau=van_rossum_tau)
        else:
            per_sample = van_rossum_loss(resp_spike, gt, tau=van_rossum_tau)
    elif method == "soft_dtw":
        raise NotImplementedError("soft_dtw 는 후속 ablation 스텁 (§5). corr/van_rossum 사용.")
    else:
        raise ValueError(f"bad resp_method {method}")

    # 샘플 가중: 유효 프레임 0 인 샘플(전부 pad) + 저SNR(imputation) 은 resp 항 제외.
    w = torch.ones(B, device=resp_spike.device)
    if frame_mask_concat is not None:
        w = w * (frame_mask_concat.float().sum(-1) > 0).float()
    if imputation_mask is not None:
        w = w * (~imputation_mask).float()
    denom = w.sum().clamp_min(1.0)
    resp_term = (per_sample * w).sum() / denom

    # BPM: concat 신호 기반(긴 신호) — 전역 rr_bio z-score 회귀.
    if bpm_norm_mean is not None and bpm_norm_std is not None:
        std = max(float(bpm_norm_std), 1e-6)
        rr_target = (rr_bio - bpm_norm_mean) / std
    else:
        rr_target = rr_bio
    bpm_term = F.mse_loss(pred_bpm, rr_target)

    # ★ L_freq: concat 신호의 호흡대역 스펙트럼 매칭 (frame_mask 인지 → pad chunk 제외).
    #   긴 신호(6/9초)라 FFT 해상도가 의미 — 주파수 변별이 단일-chunk 보다 잘 됨.
    if lambda_freq > 0:
        l_freq = L_freq(resp_spike, gt, frame_rate=frame_rate,
                        band_lo=freq_band_lo, band_hi=freq_band_hi,
                        mask=frame_mask_concat, n_fft=freq_n_fft, mode=freq_mode)
    else:
        l_freq = torch.zeros((), device=resp_spike.device)

    # ★ H1 L_domfreq: dominant-frequency soft-argmax 매칭 (concat 경로에서만 — f0 정의됨).
    #   corr 가 못 막는 고주파 드리프트(pred 2배 빠름)를 기본주파수 직접 회귀로 차단.
    if lambda_domfreq > 0:
        l_domfreq, f_hat_pred = L_domfreq(
            resp_spike, gt, frame_rate=frame_rate,
            band_lo=freq_band_lo, band_hi=freq_band_hi,
            n_fft=freq_n_fft, mask=frame_mask_concat,
            temp=domfreq_temp, return_fhat=True)
    else:
        l_domfreq = torch.zeros((), device=resp_spike.device)
        f_hat_pred = torch.zeros((), device=resp_spike.device)

    # ★ H1' L_ratecorr: per-window dominant-freq Pearson 상관 손실(rate tracking 직접 보상).
    #   L_domfreq 가 배치평균만 맞추고 per-window 추적을 못 흘리는 한계 보완. concat 경로만.
    if lambda_ratecorr > 0:
        l_ratecorr, f_hat_pred_rc = L_ratecorr(
            resp_spike, gt, frame_rate=frame_rate,
            band_lo=freq_band_lo, band_hi=freq_band_hi,
            n_fft=freq_n_fft, mask=frame_mask_concat,
            temp=domfreq_temp, return_fhat=True)
        # domfreq 가 off 면 ratecorr 의 f_hat 을 로깅에 사용(둘 다 같은 _f_hat).
        if lambda_domfreq <= 0:
            f_hat_pred = f_hat_pred_rc
    else:
        l_ratecorr = torch.zeros((), device=resp_spike.device)

    # ★ soft-ZCR 직접 타깃 손실(ZCR 오차 직접↓). concat 경로만(긴 신호서 의미).
    if lambda_zcr > 0:
        l_zcr = L_zcr(resp_spike, gt, k=zcr_k, mask=frame_mask_concat)
    else:
        l_zcr = torch.zeros((), device=resp_spike.device)

    # corr(또는 van_rossum) 본체를 lambda_corr 로 가중(기본 1.0 → 기존 동작 보존).
    #   domfreq 켤 때 lambda_corr<1 로 corr 를 보조로 강등(붕괴 방지로 ≥0.2 권장).
    total = (lambda_corr * resp_term + lambda_bpm * bpm_term + lambda_freq * l_freq
             + lambda_domfreq * l_domfreq
             + lambda_ratecorr * l_ratecorr + lambda_zcr * l_zcr)
    if return_parts:
        return total, {"l_freq": l_freq, "l_domfreq": l_domfreq, "f_hat_pred": f_hat_pred,
                       "l_ratecorr": l_ratecorr, "l_zcr": l_zcr}
    return total
