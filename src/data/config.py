"""
Config 로더 — configs/data.yaml → 검증된 dataclass.

계약: 코드는 config 주입식(ARCHITECTURE §4·§5, 작업규칙 H). 하드코딩 금지.
모든 하이퍼파라미터(SNN_T/temporal_L/encoding/fs/window/split/seed/normalization …)는
여기서 파싱·검증되어 다른 모듈로 전달된다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import yaml


@dataclass
class PathsCfg:
    data_dir: str
    mapping_csv: str
    glob_pattern: str


@dataclass
class FsCfg:
    uwb: float
    biopac: float


@dataclass
class WindowCfg:
    half_sec: float
    target_radar_frames: int   # H_t
    n_bins: int


@dataclass
class TDimsCfg:
    """T 3종 분리 (reference_port_notes §3-4). 혼용 금지."""
    snn_T: int          # SNN(LIF) 시뮬레이션 스텝
    radar_frames: int   # 윈도우 내 UWB time 프레임 (= window.target_radar_frames)
    temporal_L: int     # Temporal Transformer 입력 윈도우 수


@dataclass
class EncInputCfg:
    method: str         # rate | delta | threshold
    delta_threshold: float
    threshold_value: Optional[float]
    # threshold 인코딩 임계 (FIX 3, H2). 입력은 z-score 정규화된 윈도우 가정.
    #   threshold_value(절대 z 값)이 우선. None 이면 threshold_sigma(σ 배수, z 단위)로
    #   임계 = mean(x) + sigma*std(x) 사용 → "강한 신호만" 의미 복원(median 절반-스플릿 방지).
    threshold_sigma: float = 1.0


@dataclass
class EncRespCfg:
    method: str         # rate | threshold
    threshold_value: Optional[float]


@dataclass
class EncodingCfg:
    input: EncInputCfg
    resp: EncRespCfg


@dataclass
class NormalizationCfg:
    method: str         # none | per_bin_zscore | global_zscore
    eps: float


@dataclass
class SplitCfg:
    scheme: str         # grouped_kfold | loso
    n_folds: int
    seed: int
    val_within_train: bool


@dataclass
class SequenceCfg:
    causal: bool
    # FIX 4: pad_value 는 현재 미사용. sequence.py 는 pad 자리에 현재 t 인덱스를 복제하고
    #   seq_mask=False 로 보호한다(0 으로 텐서를 채우지 않음). 호환성 위해 키만 유지.
    pad_value: float


@dataclass
class RespExtractionCfg:
    source: str         # bpf_radar | peak_bin_bpf
    bpf_low_hz: float
    bpf_high_hz: float
    bpf_order: int
    peak_bin_neighbors: int


@dataclass
class GateMetaCfg:
    imputation_snr_threshold: float
    soft_alpha_tau: float


@dataclass
class LoaderCfg:
    batch_size: int
    num_workers: int
    shuffle_train: bool
    drop_last: bool


@dataclass
class ClassBalanceCfg:
    use_weighted_ce: bool
    num_classes: int


@dataclass
class DataConfig:
    paths: PathsCfg
    exclude_subjects: List[str]
    fs: FsCfg
    window: WindowCfg
    t_dims: TDimsCfg
    encoding: EncodingCfg
    normalization: NormalizationCfg
    split: SplitCfg
    sequence: SequenceCfg
    resp_extraction: RespExtractionCfg
    gate_meta: GateMetaCfg
    loader: LoaderCfg
    class_balance: ClassBalanceCfg

    # ── 검증 (계약 강제) ──────────────────────────────────────────────────
    def __post_init__(self) -> None:
        assert self.encoding.input.method in ("rate", "delta", "threshold"), \
            f"input encoding must be rate/delta/threshold, got {self.encoding.input.method}"
        assert self.encoding.resp.method in ("rate", "threshold"), \
            f"resp encoding must be rate/threshold (delta 비권장), got {self.encoding.resp.method}"
        assert self.normalization.method in ("none", "per_bin_zscore", "global_zscore"), \
            f"bad normalization.method {self.normalization.method}"
        assert self.split.scheme in ("grouped_kfold", "loso"), \
            f"bad split.scheme {self.split.scheme}"
        assert self.resp_extraction.source in ("bpf_radar", "peak_bin_bpf"), \
            f"bad resp_extraction.source {self.resp_extraction.source}"
        assert self.class_balance.num_classes == 14, \
            "위치 GT는 14클래스(0~13) 고정 (ARCHITECTURE §1)"
        # T 3종 정합: radar_frames 는 윈도우 H_t와 같아야 함
        assert self.t_dims.radar_frames == self.window.target_radar_frames, \
            "t_dims.radar_frames must equal window.target_radar_frames (T 3종 정합)"
        assert self.t_dims.temporal_L in (2, 3, 4, 5), \
            f"temporal_L ∈ {{2,3,4,5}} 스윕 대상, got {self.t_dims.temporal_L}"
        assert self.t_dims.snn_T >= 1
        assert self.window.n_bins == 361, "range_bin = 361 고정 (ARCHITECTURE §2)"


def load_config(path: str = None) -> DataConfig:
    """configs/data.yaml → DataConfig (검증 포함)."""
    if path is None:
        # 프로젝트 루트 기준 기본 경로
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, "..", "..", "configs", "data.yaml")
        path = os.path.abspath(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    # ── 환경변수 경로 오버라이드 (서버 이전용; docs/MIGRATION.md) ──────────────
    #   yaml 수정 없이 데이터 경로만 환경에 맞춰 바꿀 수 있게 한다.
    #   UWB_DATA_DIR 지정 시 data_dir 교체. mapping_csv 가 따로 지정 안 되면
    #   (UWB_MAPPING_CSV 없으면) data_dir 아래 기존 파일명으로 자동 재배치.
    env_data_dir = os.environ.get("UWB_DATA_DIR")
    env_mapping = os.environ.get("UWB_MAPPING_CSV")
    if env_data_dir:
        old_dir = raw["paths"]["data_dir"]
        raw["paths"]["data_dir"] = env_data_dir
        if not env_mapping:
            # 기존 mapping_csv 의 파일명만 떼어 새 data_dir 에 붙임
            mc = raw["paths"].get("mapping_csv", "")
            raw["paths"]["mapping_csv"] = os.path.join(env_data_dir, os.path.basename(mc)) if mc else mc
    if env_mapping:
        raw["paths"]["mapping_csv"] = env_mapping

    enc = raw["encoding"]
    cfg = DataConfig(
        paths=PathsCfg(**raw["paths"]),
        exclude_subjects=list(raw.get("exclude_subjects", [])),
        fs=FsCfg(**raw["fs"]),
        window=WindowCfg(**raw["window"]),
        t_dims=TDimsCfg(**raw["t_dims"]),
        encoding=EncodingCfg(
            input=EncInputCfg(**enc["input"]),
            resp=EncRespCfg(**enc["resp"]),
        ),
        normalization=NormalizationCfg(**raw["normalization"]),
        split=SplitCfg(**raw["split"]),
        sequence=SequenceCfg(**raw["sequence"]),
        resp_extraction=RespExtractionCfg(**raw["resp_extraction"]),
        gate_meta=GateMetaCfg(**raw["gate_meta"]),
        loader=LoaderCfg(**raw["loader"]),
        class_balance=ClassBalanceCfg(**raw["class_balance"]),
    )
    return cfg


if __name__ == "__main__":
    c = load_config()
    print("Config OK")
    print("  snn_T =", c.t_dims.snn_T, "radar_frames(H_t) =", c.t_dims.radar_frames,
          "temporal_L =", c.t_dims.temporal_L)
    print("  input enc =", c.encoding.input.method, "| resp enc =", c.encoding.resp.method)
    print("  split =", c.split.scheme, c.split.n_folds, "fold | seed", c.split.seed)
    print("  exclude =", c.exclude_subjects)
