"""
Spike 인코딩 — 입력(레이더) · 호흡(GT).

진실의 원천:
  - ARCHITECTURE §3 (호흡 spike 도메인), §5 (인코딩 미정 → ablation)
  - reference_port_notes §3-3 (rate/threshold/delta 후보), §3-4 (T 3종 분리)
  - reports/eda/eda_full.md §6-2 (입력 delta, 호흡 threshold 권고)

★ T 3종 분리 (혼용 금지):
    snn_T        : LIF 시뮬레이션 스텝 (이 모듈의 rate 인코딩이 repeat 하는 축)
    radar_frames : 윈도우 내 time 프레임 H_t (윈도잉 산출물의 시간 축; 여기서 안 만듦)
    temporal_L   : Temporal Transformer 윈도우 수 (sequence.py 담당)

설계:
  - 입력 인코딩은 (정규화된) float 윈도우 (..., H_t, 361) 를 받아
    spike-스럽게 변환. 단, **SNN_T repeat 은 모델 forward 책임**(reference 패턴
    x.unsqueeze(0).repeat(T,...)). 여기서는 spike train 변환만 하고 T 축은 만들지 않는다.
    → encode_input 출력 shape = 입력과 동일 (..., H_t, 361), 값은 {-1,0,1}/{0,1}/float.
  - 모든 함수는 float 입력 → 인코딩된 텐서(같은 dtype 계열) 반환. 누수 없음(샘플 내부 연산).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


# ── 입력 인코딩 ─────────────────────────────────────────────────────────────
def encode_input_rate(x: np.ndarray) -> np.ndarray:
    """
    Rate 유사: 연속값 그대로 통과 (모델이 SNN_T repeat → LIF 막전위 누적으로
    rate-coding 구현; reference cifar10 패턴). shape 불변.
    값 범위: 정규화된 float (z-score 후 대략 [-수, +수]).
    """
    return x.astype(np.float32, copy=False)


def encode_input_delta(x: np.ndarray, threshold: float = 0.0,
                       time_axis: int = -2) -> np.ndarray:
    """
    Delta(시간차분) 인코딩: 인접 프레임 차분 → 부호 spike {-1,0,+1}.
    이벤트성(모션) 강조 (EDA §6-2 권고 기본).

    x shape: (..., H_t, 361). time_axis = H_t 축(기본 -2).
    출력 shape 동일. 첫 프레임 차분=0.
    |diff| > threshold 인 위치만 spike(부호). threshold=0 이면 부호만(미세변화 포함).
    """
    diff = np.diff(x, axis=time_axis)
    # 첫 프레임 자리 0 패딩 → 길이 유지
    pad_shape = list(x.shape)
    pad_shape[time_axis] = 1
    pad = np.zeros(pad_shape, dtype=x.dtype)
    diff = np.concatenate([pad, diff], axis=time_axis)
    out = np.zeros_like(diff, dtype=np.float32)
    out[diff > threshold] = 1.0
    out[diff < -threshold] = -1.0
    return out


def encode_input_threshold(x: np.ndarray,
                           threshold_value: Optional[float] = None,
                           threshold_sigma: float = 1.0) -> np.ndarray:
    """
    Threshold 인코딩: 강한 신호만 binary spike {0,1}.

    FIX 3 (H2): **입력은 z-score 정규화된 윈도우 가정**(dataset 에서 norm.transform 후 호출).
    임계 의미:
      - threshold_value(절대 z 값)가 주어지면 그 값(z 단위)을 임계로 사용.
      - None 이면 thr = mean(x) + threshold_sigma*std(x)  (σ 배수, z 단위).
        기존의 median(≈0, 절반-스플릿) 대신 "평균+σ 이상의 강한 신호만" spike → 의미 복원.
    x shape: (..., H_t, 361). 출력 동일 shape, {0,1} f32.
    """
    if threshold_value is not None:
        thr = float(threshold_value)
    else:
        thr = float(np.mean(x)) + float(threshold_sigma) * float(np.std(x))
    return (x > thr).astype(np.float32)


def _apply_frame_mask(out: np.ndarray, method: str,
                      frame_mask: np.ndarray, time_axis: int) -> np.ndarray:
    """
    FIX 1 (H3): 윈도잉 pad 프레임을 인코딩 출력에서 0(=spike 없음)으로 강제.

    frame_mask : (H_t,) bool — True=유효 프레임, False=pad (windowing 규칙과 동일 부호).
    - pad 위치(False) → 0.
    - delta: pad(0)↔유효 경계의 diff 가 가짜 spike를 만든다. diff 는 out[i]=enc(x[i]-x[i-1])
      이므로, "유효이지만 직전이 pad"인 첫 유효 프레임도 0 으로 막는다(경계 일관).
    rate(연속값)는 pad 위치만 0. threshold/rate 는 경계 frame 추가 마스킹 불필요.
    """
    if frame_mask is None:
        return out
    m = np.asarray(frame_mask, dtype=bool)
    n = out.shape[time_axis]
    assert m.shape[0] == n, f"frame_mask len {m.shape[0]} != time axis {n}"
    # pad 위치 0
    invalid = ~m
    if method == "delta":
        # 직전 프레임이 pad 인 첫 유효 프레임도 diff 경계 가짜 spike → 막는다.
        prev_pad = np.zeros_like(m)
        prev_pad[1:] = ~m[:-1]
        invalid = invalid | (m & prev_pad)
    idx = [slice(None)] * out.ndim
    ax = time_axis % out.ndim
    idx[ax] = invalid
    out[tuple(idx)] = 0.0
    return out


def encode_input(x: np.ndarray, method: str, *,
                 delta_threshold: float = 0.0,
                 threshold_value: Optional[float] = None,
                 threshold_sigma: float = 1.0,
                 time_axis: int = -2,
                 frame_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    입력 인코딩 디스패처 (config.encoding.input.method).

    frame_mask : (H_t,) bool (선택) — 윈도잉 pad 프레임 마스크(True=유효).
      주어지면 인코딩 후 pad 위치(및 delta 의 pad↔유효 경계 프레임)를 0 으로 강제해
      pad(0) 차분에서 생기는 가짜 spike 를 제거(FIX 1, H3).
    threshold_sigma : threshold 인코딩 σ 배수(z 단위, threshold_value=None 일 때) — FIX 3.
    """
    if method == "rate":
        out = encode_input_rate(x)
    elif method == "delta":
        out = encode_input_delta(x, threshold=delta_threshold, time_axis=time_axis)
    elif method == "threshold":
        out = encode_input_threshold(x, threshold_value=threshold_value,
                                     threshold_sigma=threshold_sigma)
    else:
        raise ValueError(f"unknown input encoding method: {method}")
    if frame_mask is not None:
        out = _apply_frame_mask(out, method, frame_mask, time_axis)
    return out


# ── 호흡 GT 인코딩 (delta 비권장) ───────────────────────────────────────────
def encode_resp_threshold(x: np.ndarray,
                          threshold_value: Optional[float] = None) -> np.ndarray:
    """
    호흡 1D 파형 → binary spike {0,1}. 기본 threshold = 평균(0 교차 proxy).
    x shape: (..., L_resp,). 출력 동일 shape.
    spike-vs-spike(van Rossum) 비교용 (ARCHITECTURE §3 Head3 A안).
    """
    if threshold_value is None:
        thr = float(np.mean(x))
    else:
        thr = float(threshold_value)
    return (x > thr).astype(np.float32)


def encode_resp_rate(x: np.ndarray) -> np.ndarray:
    """
    호흡 rate 유사: min-max 정규화한 연속값 [0,1] (모델이 stochastic/T-repeat 시 활용).
    x shape 불변.
    """
    x = x.astype(np.float32)
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def encode_resp(x: np.ndarray, method: str, *,
                threshold_value: Optional[float] = None) -> np.ndarray:
    """호흡 인코딩 디스패처 (config.encoding.resp.method)."""
    if method == "threshold":
        return encode_resp_threshold(x, threshold_value=threshold_value)
    if method == "rate":
        return encode_resp_rate(x)
    raise ValueError(f"unknown resp encoding method (delta 비권장): {method}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 51, 361)).astype(np.float32)  # (W, H_t, bin)
    for m in ("rate", "delta", "threshold"):
        e = encode_input(x, m)
        uniq = np.unique(e)[:5]
        print(f"input {m:9s}: shape {e.shape} dtype {e.dtype} sample_uniq {uniq}")
    r = rng.standard_normal((3, 375)).astype(np.float32)
    for m in ("threshold", "rate"):
        e = encode_resp(r, m)
        print(f"resp  {m:9s}: shape {e.shape} range [{e.min():.2f},{e.max():.2f}]")
