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
    method: str              # concat | mean | cross_attention  (윈도우 com/tv feat 결합)
    # ── cross_attention (신규, 두 레이더 bin-level 상보성 활용) ────────────────
    #   글로벌 풀링 전 range-bin 토큰에서 양방향 교차어텐션. method=cross_attention 시만 사용.
    ca_n_heads: int = 4          # 교차어텐션 head (embed_dims % ca_n_heads == 0).
    ca_depth: int = 1            # 양방향 cross 블록 반복(1~2).
    ca_mlp_ratio: float = 2.0
    ca_dropout: float = 0.0
    ca_range_pool: bool = True   # True=range-bin 토큰(N≈91, 시간평균). False=full grid(N≈1183, 비쌈).
    ca_max_tokens: int = 128     # 위치 임베딩 최대 토큰(>= N_tok).
    ca_share_pos: bool = True    # com/tv range 위치 임베딩 공유.
    # ── 레이더별 분리 stem (COM collapse 대응 토글) ────────────────────────────
    #   True 면 com/tv 가 독립 Spikformer backbone 가중치를 가짐(파라미터 ~2배). False=공유(기본).
    separate_stem: bool = False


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
    # v2: SNR 입력 토글(무효 판명 → 기본 False 권장 시 yaml 에서). True=v1 동작.
    use_snr: bool = True
    # phase-fusion: motion-residual(호흡대역 에너지비)로 α 재가중 (probe 레버).
    use_residual: bool = False


@dataclass
class AdaptiveBandCfg:
    """v2 ★ Learnable Location-Conditioned Adaptive Bin-Band (§3-2)."""
    enabled: bool = False    # False → v1 Path B 동작(기존 보존).
    hidden: int = 32
    init_mu: float = 230.0   # μ 초기 bin (데이터 peak-bin 평균대).
    init_width: float = 8.0  # w 초기 폭(bin).
    min_width: float = 2.0   # 폭 하한.
    tau_b: float = 3.0       # band edge sharpness (작을수록 hard).
    per_radar: bool = True   # com/tv 각자 MLP.
    normalize: bool = True   # Σm 로 나눠 평균화.
    loc_emb_dim: int = 16    # 공유 loc 임베딩 차원 (gate ext_emb 와 공유).
    # ★ v2-r3: μ 진폭 압축 수정용 파라미터화 키.
    mu_scale: float = 120.0       # μ = init_mu + raw·mu_scale. raw 1unit 당 bin 이동(전범위 일정).
    clamp_margin: float = 40.0    # soft-clamp 경계 부드러움(bin). 경계만 tanh 포화, 중앙 선형.
    last_init_scale: float = 0.5  # band MLP last Linear weight 초기 스케일(구 0.05 → 진폭 압축).
    # ★ v2-hybrid (2026-06-05): bin 선택 메커니즘 재설계.
    select_mode: str = "hybrid"   # loc_mlp(구) | energy_attn | hybrid(신규 기본).
    scorer_type: str = "energy"   # energy(log 시간에너지·affine) | conv(작은 Conv1d).
    tau_a: float = 1.0            # attention softmax 온도(작을수록 hard 선택).
    prior_k: float = 2.0          # 위치 prior bias 폭 배율(σ≈w_prior·k). 클수록 약한 영역제한.
    scorer_hidden: int = 8        # conv scorer hidden 채널.
    scorer_kernel: int = 5        # conv scorer time kernel.
    # ★ v2.1 multi-bin (|corr| 0.52 천장 돌파 시도): band 안을 K bin 으로 유지(에너지가중
    #   1D 압축 대신) → 학습형 K→1 결합(Conv1d, 재구성 목적함수로 최적화). K=1=현행 1D(호환).
    multibin_k: int = 1           # 1=기존 1D 가중합. K>1=K soft sub-band 추출 + 학습형 결합.
    combiner_hidden: int = 8      # _MultiBinCombiner 의 hidden 채널(K>1 일 때만).


@dataclass
class SpikeEncoderCfg:
    """v2: 융합 1D 호흡 → spike train (surrogate)."""
    enabled: bool = False
    surrogate_alpha: float = 2.0
    init_scale: float = 1.0   # 입력전류 affine scale 초기값(정규화 후 z≈±1 → ~1).
    init_shift: float = 1.0   # 입력전류 affine shift 초기값(>0 → 초기 발화 보장).
    normalize: bool = True    # per-sample z-score(시간축). raw-BPF 융합 1D 스케일 붕괴 방지.
    # ── (A) sequential-LIF: 호흡 시계열(L*F 프레임)을 LIF '시간축'으로 흘려 막전위가
    #    호흡을 따라 적분하게 함. snn_T-repeat(정적 rate code) 대신. dt=1/17s.
    sequential: bool = False
    seq_tau: float = 5.0          # 막전위 시상수(step). beta=1-1/τ. τ=5→beta=0.8, τ_m≈0.3s.
    seq_threshold: float = 1.0    # 발화 임계(정규화 단위분산 입력 기준). breath-count 직결.
    # ── (B) 학습형: τ(beta)·threshold 를 학습 파라미터로. seq_* 는 초기값.
    learn_params: bool = False
    seq_tau_min: float = 1.5      # 학습형 τ 하한(안정).


@dataclass
class Head3Cfg:
    hidden: int
    # FIX H4: Head3 호흡 입력원 (§6 ablation). model.py 에서 분기 소비.
    #   v1: gate_blended | com_only | tv_only | mean.
    #   v2 추가: adaptive_band (Learnable Adaptive Bin-Band, §3-2 제안).
    #   ★ UPPER-BOUND PROBE: oracle (GT 로 chunk별 더 나은 레이더 선택). 배포 모델 아님.
    #     선택이 완벽할 때의 재구성 상한(|corr| 천장) 측정 전용. temporal_concat 경로에서만.
    resp_source: str
    # v2: BPM 헤드 bias init (§3-2 처방: z-score 정규화 → 0; v1 호환 21.1).
    bpm_bias_init: float = 0.0
    # ★ E1 결정적 격리 대조군 (snn_timeseries_suitability §4 E1):
    #   "snn"=현행(SpikeEncoder1D + LIF Head3, 기본·backward-compat).
    #   "ann"=호흡 경로에서 spike 인코딩 우회 + LIF→GELU 동등용량 ANN Head3.
    #   ann≈snn → SNN 무죄, ann≫snn → SNN 범인.
    neuron_type: str = "snn"


@dataclass
class DualRadarCfg:
    """★ 직교(90°) 두 레이더 JOINT 결합 (2026-06-15, 사용자 요청 A+B).

    기존 gate 는 resp = α·com+(1−α)·tv (볼록결합=소프트 선택) → 상보·직교 정보 손실.
    대신 두 레이더를 **끝까지 멀티채널**로 Head3 에 투입해 학습형 비선형 결합:
      채널 = [α-blended(위치게이트 유지), resp_com, resp_tv] (+ use_complex: |z|=√(com²+tv²), cross=com·tv).
    z=com+i·tv 의 magnitude·교차항이 90° quadrature 관계를 명시 노출 → Head3 conv1(K→hidden) 가 학습.

    enabled=False → 기존 1채널(gate 1D). temporal_concat 경로 전용.
    """
    enabled: bool = False
    use_complex: bool = True   # True 면 |z|·cross 채널 추가(K=5), False 면 [blended,com,tv](K=3).


@dataclass
class MotionCondCfg:
    """★ A-FuseNet식 motion-conditioned waveform reconstruction (2026-06-15).

    배경: 호흡 rate 는 정보이론적 천장(reports/respiration_bounded_negative.md). 그러나 파형
      |corr|~0.22–0.35 로 0이 아니어서, Yang et al. RS2021 A-FuseNet 처럼 **운동 정보로 조건화**해
      파형 재구성을 개선할 여지를 검증. 단일/직교결합·위상은 이미 이득 0 — 이건 *학습형* 조건화.

    구현: temporal_concat 경로에서 motion descriptor(=resp_bins range-centroid 변위 + snr 시퀀스
      변동)를 MotionConditioner MLP 로 인코딩 → Head3 conv1/bn1 출력에 **FiLM**(scale·shift) 변조.
      identity-init(마지막 Linear=0) → enabled 라도 init 시 baseline 과 동일(γ=β=0). 학습으로만 분기.

    enabled=False → 기존 동작 보존(회귀 없음). temporal_concat 경로에서만 효과.
    """
    enabled: bool = False
    hidden: int = 16          # MotionConditioner MLP hidden.


@dataclass
class TemporalConcatCfg:
    """v2.1 ★ longer-context: per-chunk 추출 → 시간순 concat → 6/9초 호흡 (§3-2 v2.1).

    배경: 3초 chunk 한 개로는 호흡 특징(peak interval/ZCR/BPM)이 GT 조차 미정의
      (peak≤1, FFT 1bin). 각 chunk 를 적응 bin-band 로 추출(chunk별 51frame 1D) → 시간순
      concat → 6초(2 chunk)/9초(3 chunk) 연속 호흡 1D → 이 긴 신호로 spike·Head3·손실.
      pad chunk(seq_mask=False)는 0 + 마스크 보존(loss/BPM 서 제외).

    enabled=False → 기존 단일-3초 chunk 경로(현재-t 만) 동작 보존 (회귀 없음).

    데이터 인터페이스(pipeline-engineer 제공 — 가정, model docstring 참조):
      resp_bins_seq_com/tv : (B, L, 51, 361)  각 chunk per-bin BPF 호흡(시퀀스 [t-L+1..t]).
      resp_gt_seq          : (B, L, 750)      각 chunk BIOPAC GT segment.
      (seq_mask (B,L) 는 기존 입력 재사용 — 유효/pad chunk.)
    """
    enabled: bool = False
    # 학습형 시간 extent (위치조건 soft chunk weight g_l). 우선 균등(False=전부 사용).
    #   True 면 loc_emb → MLP → g_l (chunk별 가중, seq_mask 곱). 훅만; 기본 비활성.
    learn_extent: bool = False
    extent_hidden: int = 16


@dataclass
class LossCfg:
    alpha_loc: float
    beta_act: float          # 0.0 (휴면)
    gamma_resp: float
    lambda_bpm: float
    resp_method: str         # corr | van_rossum | soft_dtw
    use_weighted_ce: bool
    van_rossum_tau: float
    # v2 BPM 처방(§3-2): rr_bio z-score 정규화 통계. None 이면 정규화 off(v1 raw MSE).
    bpm_norm_mean: Optional[float] = None   # 예 21.1 (EDA 전역 평균).
    bpm_norm_std: Optional[float] = None    # 예 2.2 (EDA 전역 std).
    # v2 라운드2: μ aux anchor 가중. 0 → 비활성(라운드1). adaptive_band.enabled 시만 효과.
    lambda_band: float = 0.0
    # v2 라운드3: w anchor 상대가중(L_band 내부, λ_band 와 곱해짐). 0 → μ 만 지도(라운드2).
    lambda_w: float = 0.0
    # ★ v2.1 진단 처방: L_freq(호흡대역 스펙트럼 매칭) 가중. 0 → 비활성(기존 corr 동작 보존).
    #   1-|corr| 가 주파수 미벌점 → pred 가 GT 보다 빠른 진동(BPM 추적 실패) 교정.
    lambda_freq: float = 0.0
    freq_band_lo: float = 0.1     # 호흡대역 하한(Hz) ≈ 6 BPM.
    freq_band_hi: float = 0.6     # 호흡대역 상한(Hz) ≈ 36 BPM.
    freq_n_fft: Optional[int] = None   # rfft zero-pad 길이(저주파 해상도↑). None → T.
    freq_mode: str = "mse"        # mse(분포 L2) | cos(1-cos 유사도).
    freq_frame_rate: float = 17.0  # 프레임율(Hz). uwb=17Hz 격자.
    # ★ H1 (resp_loss_redesign §2): dominant-frequency soft-argmax 매칭(주도) + corr 강등.
    #   1-|corr| 가 scale·sign 불변이라 고주파 보상 → pred 가 GT 보다 빠른 진동(드리프트).
    #   기본주파수(f0)를 직접 회귀해 차단. lambda_domfreq=0 → 기존 동작 보존(concat 경로만 효과).
    lambda_domfreq: float = 0.0   # domfreq 항 가중(예 1.0=주도). 0 → 비활성.
    domfreq_temp: float = 0.1     # soft-argmax 온도(정규화 파워 기준). {0.05,0.1,0.2} 스윕.
    lambda_corr: float = 1.0      # corr(1-|corr|) 본체 가중. 기본 1.0=기존동작. domfreq 켤 때 ≥0.2 로 강등.
    # ★ H1' (h1_perwindow_diag): per-window rate-tracking surrogate. concat 경로만 효과.
    #   domfreq 가 배치평균만 맞추고 per-window 추적(corr)을 못 흘림 → 직접 보상.
    lambda_ratecorr: float = 0.0  # per-window dominant-freq Pearson 손실(1-r) 가중. 0=비활성.
    lambda_zcr: float = 0.0       # soft-ZCR 직접타깃 손실 가중. 0=비활성.
    zcr_k: float = 10.0           # soft-ZCR sigmoid 기울기(클수록 hard).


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
    adaptive_band: AdaptiveBandCfg = field(default_factory=AdaptiveBandCfg)
    spike_encoder: SpikeEncoderCfg = field(default_factory=SpikeEncoderCfg)
    temporal_concat: TemporalConcatCfg = field(default_factory=TemporalConcatCfg)
    motion_cond: MotionCondCfg = field(default_factory=MotionCondCfg)
    dual_radar: DualRadarCfg = field(default_factory=DualRadarCfg)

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
        assert self.combine.method in ("concat", "mean", "cross_attention")
        if self.combine.method == "cross_attention":
            assert self.backbone.embed_dims % self.combine.ca_n_heads == 0, \
                "embed_dims % combine.ca_n_heads != 0"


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
        adaptive_band=AdaptiveBandCfg(**raw.get("adaptive_band", {})),
        spike_encoder=SpikeEncoderCfg(**raw.get("spike_encoder", {})),
        temporal_concat=TemporalConcatCfg(**raw.get("temporal_concat", {})),
        motion_cond=MotionCondCfg(**raw.get("motion_cond", {})),
        dual_radar=DualRadarCfg(**raw.get("dual_radar", {})),
    )
