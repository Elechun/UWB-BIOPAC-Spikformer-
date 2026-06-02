"""
Model config 로더 — configs/model.yaml → dataclass + data.yaml T 3종 정합 assert.

계약: ARCHITECTURE §3-1, 작업규칙 (backend config, T 3종 정합 assert).
data.yaml(t_dims) 와 정합: model.snn_T == data.t_dims.snn_T, temporal max_L >= data.temporal_L,
window H_t(=radar_frames=51)/W(361) 정합.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import yaml


@dataclass
class BackboneCfg:
    img_size_h: int          # = data.window.target_radar_frames (H_t=51)
    img_size_w: int          # = 361
    in_channels: int         # 1
    patch_size: int          # 4 (maxpool 다운샘플 보조)
    embed_dims: int          # 256
    num_heads: int           # 8
    depths: int              # 2
    mlp_ratio: float         # 4.0
    snn_T: int               # 4 (= data.t_dims.snn_T)
    maxpool_count: int       # 2 (N≈1183) | 3 (N 작게)
    drop_path_rate: float = 0.0


@dataclass
class CombineCfg:
    method: str              # concat | mean  (윈도우 com/tv feat 결합)


@dataclass
class TemporalCfg:
    n_layers: int
    n_heads: int
    mlp_ratio: float
    dropout: float
    max_L: int               # >= data.t_dims.temporal_L


@dataclass
class GateCfg:
    use_loc: bool
    detach_loc: bool
    combine_method: str      # gate | phase_align
    loc_emb_dim: int
    hidden: int
    imputation_snr: float
    soft_alpha_tau: float
    max_shift: int


@dataclass
class Head3Cfg:
    hidden: int
    # FIX H4: Head3 호흡 입력원 (§6 ablation). model.py 에서 분기 소비.
    #   gate_blended : 위치조건 게이트 결합 (제안, §6(e))  [기본]
    #   com_only     : COM 단독 (§6(a) baseline)
    #   tv_only      : TV 단독  (§6(b) baseline)
    #   mean         : 고정 평균 융합 (§6(c) baseline)
    resp_source: str


@dataclass
class LossCfg:
    alpha_loc: float
    beta_act: float          # 0.0 (휴면)
    gamma_resp: float
    lambda_bpm: float
    resp_method: str         # corr | van_rossum | soft_dtw
    use_weighted_ce: bool
    van_rossum_tau: float


@dataclass
class ModelConfig:
    backbone: BackboneCfg
    combine: CombineCfg
    temporal: TemporalCfg
    gate: GateCfg
    head3: Head3Cfg
    loss: LossCfg
    backend: str             # torch | cupy
    tau: float               # LIF tau (2.0)
    num_classes: int         # 14

    def assert_consistent(self, snn_T: int, radar_frames: int, temporal_L: int,
                          n_bins: int) -> None:
        """data.yaml T 3종 / 윈도우와 정합."""
        assert self.backbone.snn_T == snn_T, \
            f"model snn_T {self.backbone.snn_T} != data snn_T {snn_T}"
        assert self.backbone.img_size_h == radar_frames, \
            f"backbone img_size_h {self.backbone.img_size_h} != radar_frames(H_t) {radar_frames}"
        assert self.backbone.img_size_w == n_bins, \
            f"backbone img_size_w {self.backbone.img_size_w} != n_bins {n_bins}"
        assert self.temporal.max_L >= temporal_L, \
            f"temporal.max_L {self.temporal.max_L} < temporal_L {temporal_L}"
        assert self.backbone.embed_dims % self.backbone.num_heads == 0
        assert self.backbone.embed_dims % self.temporal.n_heads == 0
        assert self.backend in ("torch", "cupy")
        assert self.combine.method in ("concat", "mean")


def load_model_config(path: str = None) -> ModelConfig:
    if path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.abspath(os.path.join(here, "..", "..", "configs", "model.yaml"))
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return ModelConfig(
        backbone=BackboneCfg(**raw["backbone"]),
        combine=CombineCfg(**raw["combine"]),
        temporal=TemporalCfg(**raw["temporal"]),
        gate=GateCfg(**raw["gate"]),
        head3=Head3Cfg(**raw["head3"]),
        loss=LossCfg(**raw["loss"]),
        backend=raw["backend"],
        tau=raw["tau"],
        num_classes=raw["num_classes"],
    )
