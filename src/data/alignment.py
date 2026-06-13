"""
시간 정렬 · 리샘플 · bin→1D.

진실의 원천:
  - ARCHITECTURE §4 (정렬 규칙), §3 (bin→1D BPF), §7 R6 (raw peak-bin 무용 → BPF 필수)
  - reports/eda/eda_full.md §6-3 (bin→1D), §5 (정렬: 이미 동일구간 크롭, 길이차~0s)

규칙 (계약):
  - biopac(250Hz) ↔ uwb(17Hz) 는 *_time 시간축으로 정렬. EDA §5 확인: bio_time_final/
    time_final 모두 0~동일범위로 co-cropped (길이차 ~0s). time_shift 는 메타로 보존(이미 반영됨).
  - 윈도우별 호흡 GT segment: snr_window_centers[w] ± half_sec 를 bio_time 기준으로 잘라
    윈도우 길이(L_resp_target)로 np.interp 리샘플.
  - bin→1D:
      (a) bpf_radar     : bpf_com/bpf_tv 직접 사용 (uwb_time 타임베이스). 권장(R6).
      (b) peak_bin_bpf  : com_final/tv_final 의 peak bin(±k) → 0.2~0.5Hz BPF.

  ★ 타임베이스 동등성 (데이터 확인 2026-06-01, code-auditor C1 오탐 해소):
    uwb_time(bpf_com/bpf_tv 축)과 time_final(com_final/snr_window_centers 축)은
    t=0 공유 + 겹치는 구간 값 완전 동일(max|diff|=0.000000, uwb_time 은 길이 같거나
    +tail). 모든 snr_window_centers(≤~292.5s)는 두 축 공통 구간(≤293.9s) 안에 있으므로
    searchsorted(uwb_time, tc) == searchsorted(time_final, tc). → radar_resp_bpf 가
    bpf_com/bpf_tv 를 snr_window_centers(time_final 기준)로 인덱싱해도 정확하다.

출력:
  resp_gt_seg : (W, L_resp_target) f64  — 윈도우별 호흡 GT 파형 (정렬·리샘플)
  radar_resp  : (W, L_uwb_target) f64   — 윈도우별 레이더 1D 호흡 (com/tv)
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt

from mat_loader import SubjectRaw


# ── BPF (0.2~0.5Hz) ─────────────────────────────────────────────────────────
def bandpass_resp(x: np.ndarray, fs: float, low_hz: float, high_hz: float,
                  order: int = 4) -> np.ndarray:
    """
    호흡대역 BPF (zero-phase, sosfiltfilt). ARCHITECTURE §3 bin→1D 용.
    x: 1D. fs: 샘플레이트. 길이가 너무 짧으면 (filtfilt padlen 초과) 원신호 반환.
    """
    x = np.asarray(x, dtype=np.float64)
    nyq = fs / 2.0
    lo = max(low_hz / nyq, 1e-4)
    hi = min(high_hz / nyq, 0.999)
    if hi <= lo:
        return x
    sos = butter(order, [lo, hi], btype="bandpass", output="sos")
    # sosfiltfilt 최소 길이 가드 (FIX 5, M3).
    # scipy(1.13) sosfiltfilt 기본 padlen = 3*(2*n_sections+1) (확인 2026-06-01,
    #   scipy.signal._sosfiltfilt → _validate_pad). 요구 조건: len(x) > padlen.
    # 기존 코드의 3*n_sections(=12) 근사는 부정확 → len 26~27 에서 폴백 못 하고 크래시.
    # 정확한 임계로 가드하되, 방어적으로 try/except 폴백도 둔다(짧은 신호 → 원신호 반환).
    n_sections = sos.shape[0]
    padlen = 3 * (2 * n_sections + 1)
    if len(x) <= padlen:
        return x
    try:
        return sosfiltfilt(sos, x)
    except ValueError:
        # 가드를 통과했더라도 scipy 내부 조건 변동 대비 (짧은 신호 폴백)
        return x


# ── 윈도우 호흡 GT segment (biopac 250Hz → 리샘플) ──────────────────────────
def resp_gt_segments(raw: SubjectRaw, half_sec: float,
                     resp_len_target: int) -> np.ndarray:
    """
    윈도우별 호흡 GT 파형 segment 추출 + 리샘플.

    각 윈도우 w: 중심 tc = snr_window_centers[w], 구간 [tc-half, tc+half] 를
    bio_time(250Hz) 기준으로 잘라 resp_len_target 길이로 np.interp 리샘플.
    bio_time 과 time_final 은 동일 t=0 기준(EDA §5) → time_shift 추가 보정 불필요.

    반환: (W, resp_len_target) f64.
    """
    W = raw.n_windows
    bt = raw.bio_time          # (T_bio,) 초
    bio = raw.bpf_bio          # (T_bio,)
    out = np.zeros((W, resp_len_target), dtype=np.float64)
    for w in range(W):
        tc = float(raw.snr_window_centers[w])
        t0, t1 = tc - half_sec, tc + half_sec
        i0 = int(np.searchsorted(bt, t0))
        i1 = int(np.searchsorted(bt, t1))
        i0 = max(i0, 0)
        i1 = min(max(i1, i0 + 2), len(bio))
        seg = bio[i0:i1]
        if len(seg) < 2:
            continue
        # 윈도우 길이로 리샘플
        out[w] = np.interp(
            np.linspace(0.0, 1.0, resp_len_target),
            np.linspace(0.0, 1.0, len(seg)),
            seg,
        )
    return out


# ── 윈도우 레이더 1D 호흡 ────────────────────────────────────────────────────
def radar_resp_bpf(raw: SubjectRaw, radar: str, half_sec: float,
                   resp_len_target: int) -> np.ndarray:
    """
    (a) bpf_radar 모드: bpf_com/bpf_tv (uwb_time, 17Hz) 직접 사용해 윈도우 segment 추출.
    radar ∈ {'com','tv'}. 반환 (W, resp_len_target) f64.

    ★ window center 인덱싱은 uwb_time 기준이지만 time_final 과 겹치는 구간 값이
      완전 동일하므로(데이터 확인 2026-06-01, 모듈 상단 주석 참조) snr_window_centers
      (time_final 기준)로 searchsorted(uwb_time, tc) 해도 정확하다 — 교차 인덱싱 OK.
    """
    sig = raw.bpf_com if radar == "com" else raw.bpf_tv
    ut = raw.uwb_time
    W = raw.n_windows
    out = np.zeros((W, resp_len_target), dtype=np.float64)
    for w in range(W):
        tc = float(raw.snr_window_centers[w])
        i0 = int(np.searchsorted(ut, tc - half_sec))
        i1 = int(np.searchsorted(ut, tc + half_sec))
        i0 = max(i0, 0)
        i1 = min(max(i1, i0 + 2), len(sig))
        seg = sig[i0:i1]
        if len(seg) < 2:
            continue
        out[w] = np.interp(np.linspace(0, 1, resp_len_target),
                           np.linspace(0, 1, len(seg)), seg)
    return out


def radar_resp_peak_bin(raw: SubjectRaw, radar: str, half_sec: float,
                        resp_len_target: int, fs_uwb: float,
                        low_hz: float, high_hz: float, order: int,
                        neighbors: int = 0) -> np.ndarray:
    """
    (b) peak_bin_bpf 모드: com_final/tv_final 에서 peak bin(±neighbors) 시계열 추출
    → 0.2~0.5Hz BPF (R6: raw 는 무용, BPF 필수) → 윈도우 segment 리샘플.

    radar ∈ {'com','tv'}. 반환 (W, resp_len_target) f64.
    """
    mat = raw.com_final if radar == "com" else raw.tv_final   # (T, 361)
    pb_arr = raw.snr_peak_bin_com if radar == "com" else raw.snr_peak_bin_tv
    tfin = raw.time_final
    T, n_bins = mat.shape
    W = raw.n_windows
    out = np.zeros((W, resp_len_target), dtype=np.float64)

    for w in range(W):
        pb = int(pb_arr[w])
        pb = min(max(pb, 0), n_bins - 1)
        lo_b = max(pb - neighbors, 0)
        hi_b = min(pb + neighbors + 1, n_bins)
        sig_full = mat[:, lo_b:hi_b].mean(axis=1).astype(np.float64)   # (T,)
        sig_bpf = bandpass_resp(sig_full, fs_uwb, low_hz, high_hz, order)
        tc = float(raw.snr_window_centers[w])
        i0 = int(np.searchsorted(tfin, tc - half_sec))
        i1 = int(np.searchsorted(tfin, tc + half_sec))
        i0 = max(i0, 0)
        i1 = min(max(i1, i0 + 2), T)
        seg = sig_bpf[i0:i1]
        if len(seg) < 2:
            continue
        out[w] = np.interp(np.linspace(0, 1, resp_len_target),
                           np.linspace(0, 1, len(seg)), seg)
    return out


def radar_resp_allbins(raw: SubjectRaw, radar: str, half_sec: float,
                       resp_len_target: int, fs_uwb: float,
                       low_hz: float, high_hz: float, order: int) -> np.ndarray:
    """
    v2 per-bin 호흡 추출 — 모든 range bin(361) 보존.

    ARCHITECTURE §3-2 (v2 Adaptive Bin-Band Selector) 용. 모델이
    `resp_1D_r(t) = Σ_b m_r[b]·resp_bins_r[t,b]` (soft 연속 band 마스크 m_r)로
    bin 가중 병합하므로, 각 bin의 호흡대역 신호를 윈도우별로 보존해 넘긴다.

    추출 방식 (기존 radar_resp_peak_bin 패턴 일반화 — bin 차원만 보존):
      1. com_final/tv_final (T,361) 각 bin 열에 0.2~0.5Hz BPF를 **full time series**에
         적용(zero-phase sosfiltfilt). 윈도우 51샘플 직접 BPF는 padlen 부족 → full 후
         슬라이스(R6·기존 패턴). vectorized: sosfiltfilt(axis=0)로 361 bin 일괄.
      2. 윈도우 w 중심 tc=snr_window_centers[w] ±half_sec 를 time_final 기준 슬라이스.
      3. resp_len_target(=51) 길이로 bin별 np.interp 리샘플.

    정규화: **raw 단위(BPF만 적용, 추가 z-score 없음)**. BPF가 DC/저주파 드리프트를
      제거해 bin 간 비교 가능한 zero-mean 신호를 만들고, 모델의 band 병합 후 다시
      BPF/인코딩하므로 fold 통계 정규화 불요(누수원 제거). 윈도우별/피험자별 정규화는
      모델측 또는 후속 결정에 위임. → 누수 무관(통계 fit 없음).

    radar ∈ {'com','tv'}. 반환 (W, resp_len_target, 361) f64.
      축 순서 = (윈도우 W, frames=resp_len_target=51, bins=361).
      배치 __getitem__ 에서 target t 한 장 → (51,361), collate 후 (B,51,361).
    """
    mat = raw.com_final if radar == "com" else raw.tv_final   # (T, 361)
    tfin = raw.time_final
    T, n_bins = mat.shape
    W = raw.n_windows

    # 1. 모든 bin에 BPF (full time series, axis=0=time). bandpass_resp 와 동일 sos.
    nyq = fs_uwb / 2.0
    lo = max(low_hz / nyq, 1e-4)
    hi = min(high_hz / nyq, 0.999)
    x = mat.astype(np.float64)                                # (T, 361)
    if hi > lo:
        sos = butter(order, [lo, hi], btype="bandpass", output="sos")
        n_sections = sos.shape[0]
        padlen = 3 * (2 * n_sections + 1)
        if T > padlen:
            try:
                x = sosfiltfilt(sos, x, axis=0)               # (T, 361) bin별 BPF
            except ValueError:
                pass   # 짧은 신호 폴백: raw 유지
    # x: (T, 361) BPF 적용본 (또는 폴백 raw)

    out = np.zeros((W, resp_len_target, n_bins), dtype=np.float64)
    xt = np.linspace(0.0, 1.0, resp_len_target)
    for w in range(W):
        tc = float(raw.snr_window_centers[w])
        i0 = int(np.searchsorted(tfin, tc - half_sec))
        i1 = int(np.searchsorted(tfin, tc + half_sec))
        i0 = max(i0, 0)
        i1 = min(max(i1, i0 + 2), T)
        seg = x[i0:i1, :]                                     # (n_seg, 361)
        n_seg = seg.shape[0]
        if n_seg < 2:
            continue
        # 균일 격자 선형 리샘플(모든 bin 동일 매핑) → 인덱스 1회 계산 후 벡터 gather.
        # xt∈[0,1] 를 [0,n_seg-1] 위치로 사상, lower idx + frac 으로 선형보간.
        pos = xt * (n_seg - 1)                                 # (resp_len_target,)
        lo_i = np.floor(pos).astype(np.intp)
        hi_i = np.minimum(lo_i + 1, n_seg - 1)
        frac = (pos - lo_i)[:, None]                           # (resp_len_target,1)
        out[w] = seg[lo_i] * (1.0 - frac) + seg[hi_i] * frac   # (resp_len_target,361)
    return out


def extract_radar_resp(raw: SubjectRaw, radar: str, cfg_resp, half_sec: float,
                       resp_len_target: int, fs_uwb: float) -> np.ndarray:
    """resp_extraction.source 디스패처."""
    if cfg_resp.source == "bpf_radar":
        return radar_resp_bpf(raw, radar, half_sec, resp_len_target)
    if cfg_resp.source == "peak_bin_bpf":
        return radar_resp_peak_bin(
            raw, radar, half_sec, resp_len_target, fs_uwb,
            cfg_resp.bpf_low_hz, cfg_resp.bpf_high_hz, cfg_resp.bpf_order,
            cfg_resp.peak_bin_neighbors)
    raise ValueError(f"unknown resp_extraction.source {cfg_resp.source}")


if __name__ == "__main__":
    from config import load_config
    from mat_loader import list_subject_files, load_subject
    cfg = load_config()
    files = list_subject_files(cfg.paths.data_dir, cfg.paths.glob_pattern,
                               cfg.exclude_subjects)
    raw = load_subject(files[0][1], cfg.window.n_bins)
    # 호흡 GT 윈도우 길이 = biopac 250Hz × 3s = 750. config 에 별도 키 없으니 계산.
    L_resp = int(round(2 * cfg.window.half_sec * cfg.fs.biopac))
    gt = resp_gt_segments(raw, cfg.window.half_sec, L_resp)
    rc = extract_radar_resp(raw, "com", cfg.resp_extraction, cfg.window.half_sec,
                            cfg.window.target_radar_frames, cfg.fs.uwb)
    print(f"{raw.sub_id}: resp_gt_seg {gt.shape}  radar_resp_com {rc.shape}")
    print(f"  gt[0] range [{gt[0].min():.3f},{gt[0].max():.3f}]  "
          f"radar[0] range [{rc[0].min():.3f},{rc[0].max():.3f}]")
    # |corr| 점검 (EDA 기대 ~0.5)
    cors = []
    for w in range(raw.n_windows):
        g = np.interp(np.linspace(0,1,cfg.window.target_radar_frames),
                      np.linspace(0,1,L_resp), gt[w])
        if np.std(g) > 1e-9 and np.std(rc[w]) > 1e-9:
            cors.append(abs(np.corrcoef(g, rc[w])[0,1]))
    print(f"  mean |corr(radar_com, gt)| = {np.mean(cors):.3f} (EDA 기대 ~0.5)")
