"""
윈도잉 — per-subject 가변 윈도우.

진실의 원천: ARCHITECTURE §4 (윈도우 규칙), reports/eda/eda_full.md (W 68~113, 윈도우 3s).

규칙 (계약):
  - W = len(labels) (피험자마다 가변, 고정 길이 가정 금지).
  - 윈도우 w 중심 = snr_window_centers[w] (time_final 타임베이스). 구간 = 중심 ±half_sec(=1.5s).
  - com_final/tv_final (T, 361) 을 time_final 시각으로 인덱싱해 (H_t, 361) 슬라이스.
  - H_t target = round(2*half_sec*fs_uwb) = 51. 경계에서 부족하면 pad+mask.
  - labels 그대로 사용 (dedup/스무딩 금지).

출력 텐서 shape:
  win_radar : (W, H_t, 361) f32  per radar (com, tv)
  win_mask  : (W, H_t)      bool — True=유효 프레임, False=pad
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from mat_loader import SubjectRaw


@dataclass
class WindowedSubject:
    """
    윈도잉 결과 (numpy). W = n_windows.

    com_win  : (W, H_t, 361) f32
    tv_win   : (W, H_t, 361) f32
    mask     : (W, H_t)      bool   True=유효
    labels   : (W,)          int    위치 GT
    snr_com  : (W,)          f32
    snr_tv   : (W,)          f32
    pb_com   : (W,)          int    peak bin (com)
    pb_tv    : (W,)          int    peak bin (tv)
    centers  : (W,)          f32    윈도우 중심 시각(초)
    """
    sub_id: str
    com_win: np.ndarray
    tv_win: np.ndarray
    mask: np.ndarray
    labels: np.ndarray
    snr_com: np.ndarray
    snr_tv: np.ndarray
    pb_com: np.ndarray
    pb_tv: np.ndarray
    centers: np.ndarray

    @property
    def W(self) -> int:
        return self.com_win.shape[0]

    @property
    def H_t(self) -> int:
        return self.com_win.shape[1]


def _time_to_index(time_axis: np.ndarray, t_center: float,
                   half_sec: float, fs: float, H_t: int) -> Tuple[int, int]:
    """
    시각 t_center 에 가장 가까운 time_axis 인덱스를 중심으로 잡고,
    고정 폭(H_t) 의 대칭 윈도우 [i0, i1) 를 반환 (i1 = i0 + H_t).

    중심 인덱스 c_idx 는 **nearest**(가장 가까운 샘플) — searchsorted 삽입점(우편향)을
    좌우 이웃과 거리 비교해 보정(FIX 2, H1: off-by-one/미래편향 제거).
    윈도우는 c_idx 를 중앙 슬롯에 두도록 대칭화: i0 = c_idx - (H_t-1)//2.
    (H_t 홀수=51 이면 좌 (H_t-1)//2 = 우 H_t//2 로 c_idx 가 정중앙.)
    fs·half_sec 인자는 시그니처 호환 위해 유지(폭은 H_t 로 고정). 축 밖이면 호출부 pad.
    """
    # 중심 인덱스: time_axis 에서 t_center 와 가장 가까운 위치(nearest)
    ins = int(np.searchsorted(time_axis, t_center))
    n = len(time_axis)
    if ins <= 0:
        c_idx = 0
    elif ins >= n:
        c_idx = n - 1
    else:
        # ins-1 과 ins 중 t_center 에 더 가까운 쪽
        left = ins - 1
        c_idx = left if (t_center - time_axis[left]) <= (time_axis[ins] - t_center) else ins
    # 대칭 윈도우 (c_idx 를 중앙 슬롯에)
    i0 = c_idx - (H_t - 1) // 2
    i1 = i0 + H_t
    return i0, i1


def window_subject(raw: SubjectRaw, half_sec: float, fs_uwb: float,
                   H_t: int, n_bins: int = 361) -> WindowedSubject:
    """
    SubjectRaw → WindowedSubject. 경계는 pad+mask (계약 §4·R6 방어).

    shape 계약: com_win/tv_win (W, H_t, 361), mask (W, H_t).
    """
    W = raw.n_windows
    com = raw.com_final     # (T, 361)
    tv = raw.tv_final
    T = com.shape[0]
    tfin = raw.time_final   # (T,)

    com_win = np.zeros((W, H_t, n_bins), dtype=np.float32)
    tv_win = np.zeros((W, H_t, n_bins), dtype=np.float32)
    mask = np.zeros((W, H_t), dtype=bool)

    for w in range(W):
        tc = float(raw.snr_window_centers[w])
        i0, i1 = _time_to_index(tfin, tc, half_sec, fs_uwb, H_t)
        # 유효 원본 구간 [s0, s1) 와 대상 슬롯 [d0, d1)
        s0 = max(i0, 0)
        s1 = min(i1, T)
        if s1 <= s0:
            # 완전히 축 밖 (이론상 없음) → 전부 pad
            continue
        d0 = s0 - i0
        d1 = d0 + (s1 - s0)
        com_win[w, d0:d1, :] = com[s0:s1, :]
        tv_win[w, d0:d1, :] = tv[s0:s1, :]
        mask[w, d0:d1] = True

    return WindowedSubject(
        sub_id=raw.sub_id,
        com_win=com_win, tv_win=tv_win, mask=mask,
        labels=raw.labels.astype(np.int64),
        snr_com=raw.snr_com.astype(np.float32),
        snr_tv=raw.snr_tv.astype(np.float32),
        pb_com=raw.snr_peak_bin_com.astype(np.int64),
        pb_tv=raw.snr_peak_bin_tv.astype(np.int64),
        centers=raw.snr_window_centers.astype(np.float32),
    )


if __name__ == "__main__":
    from config import load_config
    from mat_loader import list_subject_files, load_subject
    cfg = load_config()
    files = list_subject_files(cfg.paths.data_dir, cfg.paths.glob_pattern,
                               cfg.exclude_subjects)
    raw = load_subject(files[0][1], cfg.window.n_bins)
    ws = window_subject(raw, cfg.window.half_sec, cfg.fs.uwb,
                        cfg.window.target_radar_frames, cfg.window.n_bins)
    print(f"{ws.sub_id}: com_win {ws.com_win.shape} mask {ws.mask.shape} "
          f"valid_frac={ws.mask.mean():.3f}")
    print(f"  labels[:10] = {ws.labels[:10]}  W={ws.W} H_t={ws.H_t}")
    print(f"  per-window valid frames: min={ws.mask.sum(1).min()} max={ws.mask.sum(1).max()}")
