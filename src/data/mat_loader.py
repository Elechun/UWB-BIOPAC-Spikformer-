"""
.mat (MATLAB v7.3 / HDF5) 로더.

진실의 원천:
  - ARCHITECTURE §1 (실측 필드), §2-1 (이질성 방어), §4 (파이프라인 규칙)
  - scripts/eda_phase0_full.py (검증된 h5py 로딩 패턴 재사용)

핵심 방어 규칙 (계약):
  1. 루트 그룹 = 'SyncData/'. h5py 로 로드.
  2. HDF5 transpose: com_final/tv_final 은 (T, 361) 로 정규화.
     실측상 항상 T(시간) > 361(bin) 이므로 "큰 축 = T, 작은 축 = bin".
  3. sub29 제외 (처리 필드 결측) → 글롭에서 자동 스킵.
  4. 호흡 GT alias: bpf_bio_final 우선, 없으면 biopac_final (sub02·sub07).
     호흡 GT 시간축 alias: bio_time_final 우선, 없으면 biopac_time_final.
  5. 두 타임베이스 분리:
       - time_final(0~293.9s, 17Hz, len=4998) : com_final/tv_final 축.
       - uwb_time  (0~296.1s, 17Hz, len=5035) : bpf_com/bpf_tv (preprocessed) 축.
       - bio_time_final(250Hz, len=73486)      : bpf_bio_final 축.
     윈도우(snr_window_centers)는 time_final 타임베이스(t=0 공유).

반환 컨테이너 = SubjectRaw (numpy, 미가공 정규화 shape).
"""
from __future__ import annotations

import csv
import glob
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

ROOT = "SyncData"


# ── 저수준 필드 접근 (EDA 스크립트 패턴) ───────────────────────────────────
def _load_scalar(sg, key: str) -> Optional[float]:
    if key not in sg:
        return None
    return float(np.array(sg[key]).flat[0])


def _load_1d(sg, key: str) -> Optional[np.ndarray]:
    """필드 → 1D float64 (squeeze)."""
    if key not in sg:
        return None
    return np.array(sg[key]).squeeze().astype(np.float64)


def _load_2d_time_bin(sg, key: str, n_bins: int = 361) -> Optional[np.ndarray]:
    """
    2D 레이더 맵 → (T, n_bins) f32 로 정규화.
    HDF5 transpose 방어: 큰 축 = T(시간), 작은 축 = bin (계약 규칙 2).
    """
    if key not in sg:
        return None
    a = np.array(sg[key])
    if a.ndim != 2:
        raise ValueError(f"{key} expected 2D, got shape {a.shape}")
    # 작은 축이 bin. 항상 T > bin.
    if a.shape[0] < a.shape[1]:
        a = a.T
    assert a.shape[0] > a.shape[1], f"{key}: T({a.shape[0]}) must exceed bin({a.shape[1]})"
    assert a.shape[1] == n_bins, \
        f"{key}: bin dim {a.shape[1]} != expected {n_bins} (ARCHITECTURE §2)"
    return a.astype(np.float32)


def _get_field_alias(sg, candidates: List[str]) -> Tuple[Optional[str], Optional[np.ndarray]]:
    """후보 중 처음 존재하는 필드 (name, 1d-array) 반환 (EDA get_field 패턴)."""
    for c in candidates:
        if c in sg:
            return c, _load_1d(sg, c)
    return None, None


# ── subject_mapping.csv ────────────────────────────────────────────────────
@dataclass
class SubjectMapEntry:
    new_num: int          # 1..46 (sub01..sub46)
    sub_id: str           # 'sub01'
    orig_num: int
    orig_name: str
    path: str             # 실제 .mat 절대경로 (dst)


def load_subject_mapping(csv_path: str) -> Dict[str, SubjectMapEntry]:
    """
    subject_mapping.csv → {sub_id: SubjectMapEntry}.
    컬럼: new_num, orig_num, orig_name, src, dst.
    sub_id 는 new_num 기준 'subNN' (dst 파일명과 정합).
    """
    out: Dict[str, SubjectMapEntry] = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            new_num = int(row["new_num"])
            sub_id = f"sub{new_num:02d}"
            out[sub_id] = SubjectMapEntry(
                new_num=new_num,
                sub_id=sub_id,
                orig_num=int(row["orig_num"]),
                orig_name=row["orig_name"],
                path=row["dst"],
            )
    return out


def _sub_id_from_fname(fname: str) -> str:
    """SyncData_sub01_1_SCY.mat → 'sub01'."""
    m = re.search(r"(sub\d+)", os.path.basename(fname))
    if not m:
        raise ValueError(f"cannot parse sub id from {fname}")
    return m.group(1)


def list_subject_files(data_dir: str, glob_pattern: str,
                       exclude: List[str]) -> List[Tuple[str, str]]:
    """
    데이터 디렉토리에서 (sub_id, path) 목록을 정렬해 반환.
    exclude(예: ['sub29']) 는 자동 스킵 (계약 규칙 3).
    """
    files = sorted(glob.glob(os.path.join(data_dir, glob_pattern)))
    out: List[Tuple[str, str]] = []
    excl = set(exclude or [])
    for fp in files:
        sid = _sub_id_from_fname(fp)
        if sid in excl:
            continue
        out.append((sid, fp))
    return out


# ── 피험자 원시 데이터 컨테이너 ────────────────────────────────────────────
@dataclass
class SubjectRaw:
    """
    한 피험자의 원시(미가공) 필드. numpy.

    shape 계약 (W = len(labels), 피험자마다 가변; ARCHITECTURE §1·§4):
      com_final / tv_final : (T_uwb, 361) f32        — time_final 타임베이스(17Hz)
      labels               : (W,) int  [0..13]       — 위치 GT, 그대로 사용(dedup 금지)
      snr_com / snr_tv     : (W,) f64                — 윈도우 스칼라 SNR (게이트)
      snr_peak_bin_com/tv  : (W,) int  [0..360]      — 윈도우 peak bin
      snr_window_centers   : (W,) f64  [초]          — 윈도우 중심(time_final 타임베이스)
      bpf_com / bpf_tv     : (T_pre,) f64            — uwb_time 타임베이스(17Hz, preprocessed)
      bpf_bio              : (T_bio,) f64            — 호흡 GT 파형 (bio_time 타임베이스, 250Hz)
      bio_time             : (T_bio,) f64  [초]
      time_final           : (T_uwb,) f64  [초]
      uwb_time             : (T_pre,) f64  [초]
      rr_bio               : scalar  [BPM]           — 전역 BPM GT
      time_shift           : scalar  [초]            — UWB↔BIOPAC 동기 오프셋(메타)
      fs_uwb / fs_biopac   : scalar
    """
    sub_id: str
    path: str

    com_final: np.ndarray
    tv_final: np.ndarray
    labels: np.ndarray
    snr_com: np.ndarray
    snr_tv: np.ndarray
    snr_peak_bin_com: np.ndarray
    snr_peak_bin_tv: np.ndarray
    snr_window_centers: np.ndarray
    bpf_com: np.ndarray
    bpf_tv: np.ndarray
    bpf_bio: np.ndarray
    bio_time: np.ndarray
    time_final: np.ndarray
    uwb_time: np.ndarray
    rr_bio: float
    time_shift: float
    fs_uwb: float
    fs_biopac: float

    # 메타 (방어/추적용)
    bio_gt_field: str = ""          # 실제 사용된 호흡 GT 필드명
    bio_time_field: str = ""        # 실제 사용된 호흡 시간축 필드명
    n_windows: int = 0

    def __post_init__(self) -> None:
        W = len(self.labels)
        self.n_windows = W
        # ── shape/범위 계약 강제 ──────────────────────────────────────────
        assert self.com_final.shape[1] == 361 and self.tv_final.shape[1] == 361
        assert self.com_final.shape[0] == self.tv_final.shape[0], "com/tv T mismatch"
        for name, arr in (("snr_com", self.snr_com), ("snr_tv", self.snr_tv),
                          ("snr_peak_bin_com", self.snr_peak_bin_com),
                          ("snr_peak_bin_tv", self.snr_peak_bin_tv),
                          ("snr_window_centers", self.snr_window_centers)):
            assert len(arr) == W, f"{self.sub_id}: {name} len {len(arr)} != W {W}"
        assert self.labels.min() >= 0 and self.labels.max() <= 13, \
            f"{self.sub_id}: labels out of [0,13]"
        assert self.labels.dtype.kind in "iu", "labels must be int"
        # 타임베이스 길이 정합
        assert len(self.time_final) == self.com_final.shape[0], \
            f"{self.sub_id}: time_final len != com_final T"
        assert len(self.uwb_time) == len(self.bpf_com) == len(self.bpf_tv), \
            f"{self.sub_id}: uwb_time/bpf_com/bpf_tv length mismatch"
        assert len(self.bio_time) == len(self.bpf_bio), \
            f"{self.sub_id}: bio_time/bpf_bio length mismatch"
        # 윈도우 중심은 time_final 범위 내
        assert self.snr_window_centers.max() <= self.time_final[-1] + 1e-6, \
            f"{self.sub_id}: window center beyond time_final"


def load_subject(path: str, n_bins: int = 361) -> SubjectRaw:
    """
    한 .mat 파일 → SubjectRaw. 계약 규칙 1~5 적용.

    raises: KeyError 류 (필수 필드 결측 시) — sub29 같은 손상 파일은
            list_subject_files 단계에서 제외되므로 여기 도달하지 않는다.
    """
    sub_id = _sub_id_from_fname(path)
    with h5py.File(path, "r") as f:
        sg = f[ROOT]

        com = _load_2d_time_bin(sg, "com_final", n_bins)
        tv = _load_2d_time_bin(sg, "tv_final", n_bins)
        if com is None or tv is None:
            raise KeyError(f"{sub_id}: com_final/tv_final 결측 (손상 파일?)")

        labels = _load_1d(sg, "labels")
        if labels is None:
            raise KeyError(f"{sub_id}: labels 결측")
        labels = np.rint(labels).astype(np.int64)

        snr_com = _load_1d(sg, "snr_com")
        snr_tv = _load_1d(sg, "snr_tv")
        pb_com = np.rint(_load_1d(sg, "snr_peak_bin_com")).astype(np.int64)
        pb_tv = np.rint(_load_1d(sg, "snr_peak_bin_tv")).astype(np.int64)
        centers = _load_1d(sg, "snr_window_centers")

        bpf_com = _load_1d(sg, "bpf_com")
        bpf_tv = _load_1d(sg, "bpf_tv")

        # 호흡 GT alias (계약 규칙 4)
        bio_field, bpf_bio = _get_field_alias(sg, ["bpf_bio_final", "biopac_final"])
        if bpf_bio is None:
            raise KeyError(f"{sub_id}: 호흡 GT(bpf_bio_final/biopac_final) 결측")
        bio_time_field, bio_time = _get_field_alias(
            sg, ["bio_time_final", "biopac_time_final"])
        if bio_time is None:
            raise KeyError(f"{sub_id}: 호흡 시간축(bio_time_final/biopac_time_final) 결측")

        # alias 길이 정합 보정: biopac_final(73500) vs biopac_time_final(73500),
        # 하지만 bpf_bio_final(73486)과 biopac_time_final(73500)을 섞으면 길이 불일치.
        # → bio_field/bio_time_field 가 같은 도메인(둘 다 final 또는 둘 다 biopac)이 되도록
        #   짧은 쪽에 맞춰 자른다(공통 t=0 시작, 동일 250Hz).
        if len(bpf_bio) != len(bio_time):
            n = min(len(bpf_bio), len(bio_time))
            bpf_bio = bpf_bio[:n]
            bio_time = bio_time[:n]

        time_final = _load_1d(sg, "time_final")
        uwb_time = _load_1d(sg, "uwb_time")
        if uwb_time is None:
            # 폴백: bpf_com 길이만큼 17Hz 가정
            fs_u = _load_scalar(sg, "Fs_uwb") or 17.0
            uwb_time = np.arange(len(bpf_com)) / fs_u

        rr_bio = _load_scalar(sg, "rr_bio")
        time_shift = _load_scalar(sg, "time_shift")
        fs_uwb = _load_scalar(sg, "Fs_uwb") or 17.0
        fs_biopac = _load_scalar(sg, "Fs_biopac") or 250.0

        # ── 절대시계 오프셋 보정 (sub07형, 2026-06-09) ───────────────────────────
        # 일부 파일(sub07)은 time_final/uwb_time/bio_time 가 절대시계(t0≈30s)로 저장돼
        # snr_window_centers(0-based, 녹화상대시각)와 origin 이 불일치한다. 윈도잉은
        # centers 를 bio_time(resp GT)·time_final(radar peak/allbins)·uwb_time(bpf_radar)
        # 에 각각 searchsorted 하므로, 오프셋이 있으면 초반 윈도우가 t0 프레임에 고착돼
        # GT 가 2-샘플→보간 ramp→concat=sawtooth 로 깨진다(sub07 확인). 세 축 모두 centers
        # 기준(0-based)으로 정규화한다. 정상 파일은 time_final[0]≈0 → 임계 5s 미만이라 무영향.
        _c0 = float(centers[0]) if centers is not None and len(centers) else 0.0
        if time_final is not None and len(time_final) and float(time_final[0]) - _c0 > 5.0:
            time_final = time_final - float(time_final[0])
        if uwb_time is not None and len(uwb_time) and float(uwb_time[0]) - _c0 > 5.0:
            uwb_time = uwb_time - float(uwb_time[0])
        if bio_time is not None and len(bio_time) and float(bio_time[0]) - _c0 > 5.0:
            bio_time = bio_time - float(bio_time[0])

    return SubjectRaw(
        sub_id=sub_id, path=path,
        com_final=com, tv_final=tv, labels=labels,
        snr_com=snr_com, snr_tv=snr_tv,
        snr_peak_bin_com=pb_com, snr_peak_bin_tv=pb_tv,
        snr_window_centers=centers,
        bpf_com=bpf_com, bpf_tv=bpf_tv,
        bpf_bio=bpf_bio, bio_time=bio_time,
        time_final=time_final, uwb_time=uwb_time,
        rr_bio=rr_bio if rr_bio is not None else float("nan"),
        time_shift=time_shift if time_shift is not None else 0.0,
        fs_uwb=fs_uwb, fs_biopac=fs_biopac,
        bio_gt_field=bio_field, bio_time_field=bio_time_field,
    )


if __name__ == "__main__":
    from config import load_config
    cfg = load_config()
    files = list_subject_files(cfg.paths.data_dir, cfg.paths.glob_pattern,
                               cfg.exclude_subjects)
    print(f"subjects (sub29 제외): {len(files)}")
    mapping = load_subject_mapping(cfg.paths.mapping_csv)
    print(f"mapping entries: {len(mapping)}")
    # 첫 파일 + alias 피험자(sub02) 로드 검증
    for sid, fp in files[:2]:
        r = load_subject(fp, cfg.window.n_bins)
        print(f"  {r.sub_id}: com{r.com_final.shape} W={r.n_windows} "
              f"bio_gt={r.bio_gt_field} bio_time={r.bio_time_field} "
              f"rr={r.rr_bio:.1f} fs_uwb={r.fs_uwb}")
