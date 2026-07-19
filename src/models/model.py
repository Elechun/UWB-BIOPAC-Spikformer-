"""
UWBSNNModel — 최상위 조립 (Path A 위치 + Path B 호흡).
계약: ARCHITECTURE §3 / §3-1 (조립), reference_port_notes §4.

데이터 흐름(§3-1):
  배치 dict (src/data/dataset.py) →
  Path A: com/tv 각 윈도우 → 공유 Spikformer (각각) → feat_com/feat_tv (B,C)
          → combine(concat→Linear(2C→C) 기본 | mean) → 윈도우 feat (B,C)
          → [L 윈도우 stack] → TemporalTransformer(causal,seq_mask) → context_t (B,C)
          → Head1 logits_loc (B,14), Head2 logits_act (B,2) 스캐폴드.
  Path B: ContextAwareGate(snr_com_t,snr_tv_t, Head1 logits) → α, resp_blended (B,T_resp),
          imputation_mask → imputation 분기(이전 유효 윈도우 resp 로 대체, seq_mask 활용)
          → Head3(resp_blended) → resp spike_train (B,T_resp), pred_bpm (B,).

★ reset_net: SNN LIF 막전위는 forward 간 누적된다. **매 배치 forward 시작에서
  functional.reset_net(self) 호출 필수** (본 forward 가 자동 호출 — reset_each_forward=True
  기본). train loop 가 따로 부를 필요 없음. 단 reset_each_forward=False 로 두면 호출 측이
  매 step backward 후 reset_net(model) 책임.

shape 요약 (B=batch, L=temporal_L, H_t=51, W=361, C=embed_dims, T_resp=resp 프레임=51):
  입력 input_spike (B,L,2,H_t,W) / snr_com,snr_tv (B,L) / seq_mask (B,L) /
       resp_radar_com,resp_radar_tv (B,T_resp).
  공유 Spikformer 는 (B*L) 윈도우를 한 번에 통과(com/tv 각각) → 효율.

★ v2 데이터 인터페이스 계약 (adaptive_band.enabled=True 시 pipeline-engineer 가 제공):
  - resp_bins_com : (B, F=51, 361)  per-bin, 0.2~0.5Hz BPF·정규화된 **현재-t 윈도우** (com).
  - resp_bins_tv  : (B, F=51, 361)  동일 (tv).
    · F = window.target_radar_frames (=51, resp 프레임수). 마지막축 361 = range bin (=img_size_w).
    · 값: per-bin BPF 후 정규화(예 per-bin z-score 또는 [-1,1]). AdaptiveBinBand 가 bin 위
      soft band 마스크로 가중합 → 레이더별 1D 호흡 (B,F).
    · 없으면(구 파이프라인) forward 가 친절한 assert 로 안내. adaptive_band.enabled=False
      면 v1 폴백(resp_radar_com/tv 1D 직접 사용).

★ v2.1 데이터 인터페이스 계약 (temporal_concat.enabled=True 시 pipeline-engineer 가 제공):
  - resp_bins_seq_com : (B, L, 51, 361)  각 chunk per-bin BPF 호흡(시퀀스 [t-L+1..t], com).
  - resp_bins_seq_tv  : (B, L, 51, 361)  동일 (tv).
  - resp_gt_seq       : (B, L, 750)      각 chunk BIOPAC GT segment (loss 에서 시간순 concat).
  - seq_mask (B,L)    : 기존 입력 재사용 (유효/pad chunk).
    · longer-context: 각 chunk 를 적응 bin-band 로 추출(chunk별 51frame 1D) → 시간순 concat
      → 6초(L=2)/9초(L=3) 연속 호흡 1D → spike → Head3 (긴 신호라 호흡 특징·BPM 의미).
    · pad chunk(seq_mask=False)는 0 + frame_mask_concat(B,L*51)로 loss/BPM 서 제외.
    · 고정 길이 L*51 로 배치 일관. temporal_concat.enabled=False → 단일 3초 경로 보존.

v2 forward 추가 반환(진단): mu_com,w_com,mu_tv,w_tv (각 (B,)) — band 파라미터 grad/로깅.
v2.1 forward 추가 반환: resp_spike/resp_blended (B,L*51), frame_mask_concat (B,L*51).
v2-r2 추가 반환: band_mu_com/tv (=mu, grad), band_target_com/tv (detached energy-centroid),
  band_conc_com/tv (집중도) — μ aux anchor 손실(L_band) + 평가/플롯용.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from spikingjelly.clock_driven import functional

import torch.nn.functional as F

from .adaptive_band import AdaptiveBinBand
from .config import ModelConfig
from .cross_fusion import CrossModalFusion
from .gate import ContextAwareGate
from .heads import Head1, Head2, Head3, Head3ANN
from .spike_encoder import SpikeEncoder1D
from .spikformer import Spikformer
from .temporal_transformer import TemporalTransformer
# ★ UPPER-BOUND PROBE(oracle resp_source) 전용: chunk별 GT 정렬·corr 재사용.
#   train.py 와 동일하게 src/ 가 path 루트 → losses 는 top-level 패키지로 import.
from losses.resp import _resize_to, phase_invariant_corr_loss


class MotionConditioner(nn.Module):
    """★ A-FuseNet식 motion 조건화 (2026-06-15). motion descriptor → Head3 FiLM(γ,β).

    identity-init: 마지막 Linear weight·bias=0 → 초기 γ=β=0 (baseline 과 동일). 학습으로만 분기.
    """

    def __init__(self, n_feats: int, hidden: int, head3_hidden: int):
        super().__init__()
        self.head3_hidden = head3_hidden
        self.bn = nn.BatchNorm1d(n_feats)
        self.mlp = nn.Sequential(
            nn.Linear(n_feats, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * head3_hidden))
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()

    def forward(self, feats: torch.Tensor):
        # feats: (B, n_feats). B<2 in train → BN unstable → identity(γ=β=0).
        if feats.shape[0] < 2 and self.training:
            z = feats.new_zeros(feats.shape[0], self.head3_hidden)
            return z, z
        with torch.cuda.amp.autocast(enabled=False):
            h = self.bn(feats.float())
            gb = self.mlp(h)                       # (B, 2*head3_hidden)
        return gb.chunk(2, dim=-1)                 # gamma, beta (B, head3_hidden)


class UWBSNNModel(nn.Module):
    def __init__(self, cfg: ModelConfig, reset_each_forward: bool = True):
        super().__init__()
        self.cfg = cfg
        self.reset_each_forward = reset_each_forward
        bb = cfg.backbone
        C = bb.embed_dims

        def _make_backbone():
            return Spikformer(
                img_size_h=bb.img_size_h, img_size_w=bb.img_size_w, patch_size=bb.patch_size,
                in_channels=bb.in_channels, embed_dims=C, num_heads=bb.num_heads,
                mlp_ratio=bb.mlp_ratio, depths=bb.depths, snn_T=bb.snn_T,
                maxpool_count=bb.maxpool_count, drop_path_rate=bb.drop_path_rate,
                backend=cfg.backend, tau=cfg.tau)

        # 공유 Spikformer backbone (com/tv 같은 가중치로 각각 통과).
        self.backbone = _make_backbone()
        # 레이더별 분리 stem 토글(COM collapse 대응). True 면 TV 전용 backbone 추가.
        #   self.backbone=COM, self.backbone_tv=TV. 공유면 backbone_tv=None(둘 다 backbone).
        self.separate_stem = cfg.combine.separate_stem
        self.backbone_tv = _make_backbone() if self.separate_stem else None

        # 윈도우 com/tv feature 결합.
        self.combine_method = cfg.combine.method
        self.combine_proj = None
        self.cross_fusion = None
        if self.combine_method == "concat":
            self.combine_proj = nn.Linear(2 * C, C)
        elif self.combine_method == "cross_attention":
            self.cross_fusion = CrossModalFusion(
                dim=C, n_heads=cfg.combine.ca_n_heads, depth=cfg.combine.ca_depth,
                mlp_ratio=cfg.combine.ca_mlp_ratio, dropout=cfg.combine.ca_dropout,
                max_tokens=cfg.combine.ca_max_tokens, share_pos=cfg.combine.ca_share_pos)
            self.ca_range_pool = cfg.combine.ca_range_pool
        # else mean

        self.temporal = TemporalTransformer(
            dim=C, n_layers=cfg.temporal.n_layers, n_heads=cfg.temporal.n_heads,
            mlp_ratio=cfg.temporal.mlp_ratio, dropout=cfg.temporal.dropout,
            max_L=cfg.temporal.max_L)

        self.head1 = Head1(C, cfg.num_classes)
        self.head2 = Head2(C, 2)  # 스캐폴드, β=0 휴면

        # ── v2 토글 ─────────────────────────────────────────────────────────
        self.v2_band = cfg.adaptive_band.enabled
        self.v2_spike = cfg.spike_encoder.enabled
        # ★ E1 결정적 격리: 호흡 경로 뉴런 타입 (snn=현행 | ann=대조군).
        #   ann 면 spike 인코딩(SpikeEncoder1D) 우회 + ANN Head3(LIF→GELU) 사용.
        self.head3_neuron = getattr(cfg.head3, "neuron_type", "snn")
        assert self.head3_neuron in ("snn", "ann"), \
            f"bad head3.neuron_type {self.head3_neuron}"
        self.head3_is_ann = (self.head3_neuron == "ann")
        # ── v2.1 토글: per-chunk 추출 → 시간순 concat (longer-context) ────────
        self.temporal_concat = cfg.temporal_concat.enabled
        self.tc_learn_extent = cfg.temporal_concat.learn_extent

        # v2: 공유 위치 임베딩 (Head1 logits→softmax→Linear). AdaptiveBinBand 와 gate 가 공유.
        #   v1 에선 미사용(gate 내부 loc_emb). v2 에선 detach 정책은 각 소비처에서 적용.
        self.loc_emb_dim = cfg.adaptive_band.loc_emb_dim
        if self.v2_band:
            self.shared_loc_emb = nn.Linear(cfg.num_classes, self.loc_emb_dim)
            self.adaptive_band = AdaptiveBinBand(
                loc_emb_dim=self.loc_emb_dim, n_bins=bb.img_size_w,
                hidden=cfg.adaptive_band.hidden, init_mu=cfg.adaptive_band.init_mu,
                init_width=cfg.adaptive_band.init_width, min_width=cfg.adaptive_band.min_width,
                tau_b=cfg.adaptive_band.tau_b, per_radar=cfg.adaptive_band.per_radar,
                normalize=cfg.adaptive_band.normalize,
                mu_scale=cfg.adaptive_band.mu_scale,
                clamp_margin=cfg.adaptive_band.clamp_margin,
                last_init_scale=cfg.adaptive_band.last_init_scale,
                select_mode=cfg.adaptive_band.select_mode,
                scorer_type=cfg.adaptive_band.scorer_type,
                tau_a=cfg.adaptive_band.tau_a,
                prior_k=cfg.adaptive_band.prior_k,
                scorer_hidden=cfg.adaptive_band.scorer_hidden,
                scorer_kernel=cfg.adaptive_band.scorer_kernel,
                multibin_k=cfg.adaptive_band.multibin_k,
                combiner_hidden=cfg.adaptive_band.combiner_hidden)
        else:
            self.shared_loc_emb = None
            self.adaptive_band = None

        # gate: v2 면 공유 loc_emb 를 ext 로 주입(use_snr 토글). v1 이면 내부 loc_emb.
        gate_ext_dim = self.loc_emb_dim if self.v2_band else 0
        self.gate = ContextAwareGate(
            num_classes=cfg.num_classes, loc_emb_dim=cfg.gate.loc_emb_dim,
            hidden=cfg.gate.hidden, use_loc=cfg.gate.use_loc, detach_loc=cfg.gate.detach_loc,
            combine_method=cfg.gate.combine_method, imputation_snr=cfg.gate.imputation_snr,
            soft_alpha_tau=cfg.gate.soft_alpha_tau, max_shift=cfg.gate.max_shift,
            use_snr=cfg.gate.use_snr, ext_emb_dim=gate_ext_dim,
            use_residual=getattr(cfg.gate, "use_residual", False))

        # v2: 융합 1D → spike 인코더 (Head3 입력이 spike 가 되도록).
        if self.v2_spike:
            self.spike_encoder = SpikeEncoder1D(
                snn_T=bb.snn_T, tau=cfg.tau, backend=cfg.backend,
                surrogate_alpha=cfg.spike_encoder.surrogate_alpha,
                init_scale=cfg.spike_encoder.init_scale,
                init_shift=cfg.spike_encoder.init_shift,
                normalize=cfg.spike_encoder.normalize,
                sequential=cfg.spike_encoder.sequential,
                seq_tau=cfg.spike_encoder.seq_tau,
                seq_threshold=cfg.spike_encoder.seq_threshold,
                learn_params=cfg.spike_encoder.learn_params,
                seq_tau_min=cfg.spike_encoder.seq_tau_min)
        else:
            self.spike_encoder = None

        # ★ dual_radar(2026-06-15): 직교 두 레이더 멀티채널 결합. Head3 conv1 입력채널 K 결정.
        #   K = [α-blended, com, tv] (+ use_complex: |z|, cross) = 3 또는 5. off=1(기존).
        self.dual_radar_enabled = cfg.dual_radar.enabled
        self.dual_use_complex = cfg.dual_radar.use_complex
        if self.dual_radar_enabled:
            assert self.temporal_concat, (
                "dual_radar.enabled=True 는 temporal_concat 경로 전용(per-chunk 멀티채널 결합).")
            self.head3_in_channels = 5 if self.dual_use_complex else 3
        else:
            self.head3_in_channels = 1

        # ★ E1: ann 면 동등용량 ANN Head3(LIF→GELU·spike→continuous), 그 외 SNN Head3.
        Head3Cls = Head3ANN if self.head3_is_ann else Head3
        self.head3 = Head3Cls(hidden=cfg.head3.hidden, snn_T=bb.snn_T,
                              backend=cfg.backend, tau=cfg.tau,
                              input_is_spike=self.v2_spike,
                              bpm_bias_init=cfg.head3.bpm_bias_init,
                              in_channels=self.head3_in_channels)
        # FIX H4 / v2: Head3 호흡 입력원 (§6 ablation).
        #   v1: gate_blended|com_only|tv_only|mean. v2 추가: adaptive_band.
        self.resp_source = cfg.head3.resp_source
        assert self.resp_source in (
            "gate_blended", "com_only", "tv_only", "mean", "adaptive_band",
            "oracle"), \
            f"bad resp_source {self.resp_source}"
        if self.resp_source == "adaptive_band":
            assert self.v2_band, "resp_source=adaptive_band 인데 adaptive_band.enabled=False"
        # ★ UPPER-BOUND PROBE: oracle 은 forward 에서 GT(resp_gt_seq)로 chunk별 더 나은
        #   레이더를 선택한다 → **배포 불가**한 상한 측정 전용. temporal_concat(per-chunk
        #   추출) 경로에서만 정의(단일-chunk 경로는 미지원). 다른 resp_source 와 완전 격리.
        if self.resp_source == "oracle":
            assert self.v2_band, "resp_source=oracle 은 per-radar band 추출 전제(v2_band)."

        # ── v2.1 longer-context 검증·모듈 ────────────────────────────────────
        if self.temporal_concat:
            assert self.v2_band, (
                "temporal_concat=True 는 per-chunk Adaptive Bin-Band 추출이 전제 → "
                "adaptive_band.enabled=True 필요.")
            assert self.v2_spike, (
                "temporal_concat=True 는 concat 1D → spike 인코딩이 전제 → "
                "spike_encoder.enabled=True 필요.")
            # (선택) 학습형 시간 extent: loc_emb → chunk별 soft weight g_l. 우선 균등.
            #   훅만 — 기본 비활성(learn_extent=False). 활성 시 가용(seq_mask) chunk 위 softmax.
            if self.tc_learn_extent:
                eh = cfg.temporal_concat.extent_hidden
                self.extent_mlp = nn.Sequential(
                    nn.Linear(self.loc_emb_dim, eh), nn.GELU(),
                    nn.Linear(eh, cfg.temporal.max_L))
            else:
                self.extent_mlp = None

        # ── motion-conditioned waveform reconstruction (A-FuseNet식, 2026-06-15) ──
        #   motion descriptor(resp_bins range-centroid 변위 + snr 시퀀스 변동, 12-d) →
        #   Head3 conv1 출력 FiLM. identity-init 라 enabled 라도 init=baseline.
        self.motion_cond_enabled = cfg.motion_cond.enabled
        if self.motion_cond_enabled:
            assert self.temporal_concat, (
                "motion_cond.enabled=True 는 temporal_concat 경로 전용(per-chunk motion).")
            self.motion_cond = MotionConditioner(
                n_feats=12, hidden=cfg.motion_cond.hidden, head3_hidden=cfg.head3.hidden)
        else:
            self.motion_cond = None

    @staticmethod
    def _motion_features(rb_com, rb_tv, snr_com, snr_tv, seq_mask):
        """motion descriptor (B,12): per-chunk [range-centroid 변위 com/tv, snr com/tv] 의
        valid-chunk [mean, std, |Δ|] 집계. 운동→range 이동·snr 요동을 포착. grad 불필요."""
        with torch.no_grad():
            B, L, Fr, W = rb_com.shape
            binidx = torch.arange(W, device=rb_com.device, dtype=torch.float32)

            def cdisp(rb):
                e = rb.float() ** 2 + 1e-8                     # (B,L,Fr,W)
                cen = (e * binidx).sum(-1) / e.sum(-1)         # (B,L,Fr)
                return cen.std(dim=2)                          # (B,L) range-centroid 변위

            per = torch.stack([cdisp(rb_com), cdisp(rb_tv),
                               snr_com.float(), snr_tv.float()], dim=-1)  # (B,L,4)
            m = seq_mask.float().unsqueeze(-1)                 # (B,L,1)
            cnt = m.sum(1).clamp_min(1.0)                      # (B,1)
            mean = (per * m).sum(1) / cnt                      # (B,4)
            std = (((per - mean.unsqueeze(1)) ** 2) * m).sum(1).div(cnt).clamp_min(0).sqrt()
            d = (per[:, 1:] - per[:, :-1]).abs()               # (B,L-1,4)
            dm = (seq_mask[:, 1:].float() * seq_mask[:, :-1].float()).unsqueeze(-1)
            delta = (d * dm).sum(1) / dm.sum(1).clamp_min(1.0)  # (B,4)
            return torch.cat([mean, std, delta], dim=-1)       # (B,12)

    def _encode_windows(self, input_spike: torch.Tensor) -> torch.Tensor:
        """
        (B,L,2,H_t,W) → 윈도우 feat (B,L,C).
        com/tv 를 공유 backbone 으로 통과 후 combine.

        ★ FIX C1 (membrane 누수 방지): com·tv 를 **batch 축으로 합쳐 backbone 1회** 통과.
          기존엔 같은 backbone 으로 com→tv 를 연속 2회 호출했는데, MultiStepLIF 막전위가
          forward 간 잔존할 수 있어(tv 가 com 상태를 물려받을 위험) 계약(레이더별 독립 상태)
          위배 소지였다. cat([com,tv],0) 1회 통과는 com/tv 가 같은 forward 의 독립 배치
          샘플이 되어 막전위가 서로 섞이지 않음을 구조적으로 보장 + 백본 호출 2회→1회 효율.
          BN 통계는 com/tv 혼합되나 NormStats 가 채널 공유라 의도와 일치(OK).
          (실측: torch backend 에선 잔존 막전위 영향 ~0 이었으나 backend/구성 변화에 견고히 방어.)
        """
        B, L, two, H_t, W = input_spike.shape
        assert two == 2
        com = input_spike[:, :, 0].reshape(B * L, 1, H_t, W)   # (B*L,1,H_t,W)
        tv = input_spike[:, :, 1].reshape(B * L, 1, H_t, W)

        if self.combine_method == "cross_attention":
            # ── range-bin 토큰 (글로벌 풀링 전) → 양방향 교차어텐션 ──────────────
            #   bin-level 상보성 보존이 목적. backbone.forward_tokens 가 (B*L, N_tok, C).
            #   분리 stem 면 com/tv 가 독립 backbone 통과(막전위 자연 분리). 공유면 동일
            #   backbone 을 com/tv 순차 통과 — reset_net 은 forward 시작 1회뿐이라 막전위가
            #   섞일 수 있어 cat([com,tv],0) 1회 통과로 독립 배치 샘플화(C1 FIX 동일 원리).
            if self.separate_stem:
                tok_com = self.backbone.forward_tokens(com, self.ca_range_pool)
                tok_tv = self.backbone_tv.forward_tokens(tv, self.ca_range_pool)
            else:
                tok_both = self.backbone.forward_tokens(
                    torch.cat([com, tv], dim=0), self.ca_range_pool)  # (2*B*L,N,C)
                tok_com, tok_tv = tok_both[: B * L], tok_both[B * L:]
            feat = self.cross_fusion(tok_com, tok_tv)          # (B*L, C)
            return feat.reshape(B, L, -1)

        # ── concat | mean: 글로벌 풀링된 per-radar feature ──────────────────────
        if self.separate_stem:
            feat_com = self.backbone(com)                      # (B*L,C)
            feat_tv = self.backbone_tv(tv)
        else:
            feat_both = self.backbone(torch.cat([com, tv], dim=0))  # (2*B*L,C) 1회 통과
            feat_com, feat_tv = feat_both[: B * L], feat_both[B * L:]
        if self.combine_method == "concat":
            feat = self.combine_proj(torch.cat([feat_com, feat_tv], dim=-1))  # (B*L,C)
        else:
            feat = 0.5 * (feat_com + feat_tv)
        return feat.reshape(B, L, -1)                          # (B,L,C)

    def _path_b_temporal_concat(self, batch: dict, logits_loc: torch.Tensor,
                                snr_com: torch.Tensor, snr_tv: torch.Tensor,
                                seq_mask: torch.Tensor, loc_emb_ext: torch.Tensor) -> dict:
        """v2.1 longer-context Path B: per-chunk 추출 → 시간순 concat → spike → Head3.

        흐름(§3-2 v2.1):
          각 chunk l(0..L-1): resp_bins_seq_{com,tv}[:,l] (B,51,361) → AdaptiveBinBand
            (loc_emb 는 현재-t 공유, 추출은 각 chunk 자기 에너지) → resp_1D_l_{com,tv} (B,51)
            → 위치조건 게이트 융합 → resp_1D_l (B,51).
          시간순 concat: resp_1D_concat (B, L*51). pad chunk(seq_mask=False)는 0.
          (선택) 학습형 시간 extent: g_l (가용 chunk softmax) 로 chunk별 스케일 — 우선 균등.
          spike 인코딩: concat 1D → SpikeEncoder1D → spike (B, L*51).
          Head3: concat spike → resp_spike (B, L*51) + pred_bpm (B,).

        ★ 고정 길이 L*51 로 배치 일관. frame_mask_concat (B,L*51) 로 pad chunk 프레임을 loss
          에서 제외(BPM 도 마스크 반영). chunk 경계 위상 연속성은 in-model concat 으로 학습.

        반환 dict: resp_spike(B,L*51), pred_bpm(B,), resp_blended(B,L*51),
          frame_mask_concat(B,L*51), alpha(B,), imputation_mask(B,), + band 진단(현재-t).
        """
        assert "resp_bins_seq_com" in batch and "resp_bins_seq_tv" in batch, (
            "temporal_concat=True 는 배치에 resp_bins_seq_com/tv (B,L,51,361) 필요. "
            "구 파이프라인이면 temporal_concat.enabled=False (단일-chunk 경로).")
        rb_seq_com = batch["resp_bins_seq_com"]               # (B,L,51,361)
        rb_seq_tv = batch["resp_bins_seq_tv"]
        B, L, F, W = rb_seq_com.shape

        # ★ UPPER-BOUND PROBE(oracle): forward 에서 GT 로 chunk별 더 나은 레이더를 선택.
        #   배포 불가한 상한 측정 전용(정상 학습 아님). resp_gt_seq 가 있어야 함.
        oracle = (self.resp_source == "oracle")
        if oracle:
            assert "resp_gt_seq" in batch, (
                "resp_source=oracle 은 배치에 resp_gt_seq (B,L,750) 필요(GT 로 레이더 선택). "
                "이는 의도된 UPPER-BOUND PROBE — 배포 모델은 GT 를 안 씀.")
            resp_gt_seq = batch["resp_gt_seq"]                # (B,L,L_resp) raw BIOPAC GT
        assert seq_mask.shape == (B, L), \
            f"seq_mask {tuple(seq_mask.shape)} != (B={B},L={L})"
        snr_com_t = snr_com[:, L - 1]
        snr_tv_t = snr_tv[:, L - 1]

        # (선택) 학습형 시간 extent: 가용 chunk 위 softmax 가중. 우선 균등(전부 1).
        if self.extent_mlp is not None and loc_emb_ext is not None:
            g_logits = self.extent_mlp(loc_emb_ext)[:, :L]    # (B,L)
            g_logits = g_logits.masked_fill(~seq_mask, float("-inf"))
            g = torch.softmax(g_logits, dim=-1) * seq_mask.float()  # (B,L) Σ=1 over valid
            g = g * seq_mask.float().sum(-1, keepdim=True)    # 균등 기준 평균1 로 재스케일
        else:
            g = seq_mask.float()                              # (B,L) 가용=1, pad=0 (균등)

        per_chunk_1d = []                                     # 각 (B,F)
        per_chunk_com = []                                    # dual_radar: per-chunk com 1D
        per_chunk_tv = []                                     # dual_radar: per-chunk tv 1D
        oracle_picks = []  # analysis-only: per-chunk oracle radar pick (com=1,tv=0)
        oracle_corr_com = []  # analysis-only
        oracle_corr_tv = []  # analysis-only
        last_band_out = None
        last_gate_out = None
        for l in range(L):
            rb_c = rb_seq_com[:, l]                           # (B,51,361)
            rb_t = rb_seq_tv[:, l]
            band_out = self.adaptive_band(loc_emb_ext, rb_c, rb_t)
            r1d_com = band_out["resp_1D_com"]                # (B,F)
            r1d_tv = band_out["resp_1D_tv"]
            gate_out = self.gate(snr_com_t, snr_tv_t, logits_loc,
                                 r1d_com, r1d_tv, loc_emb_ext=loc_emb_ext)
            # resp_source 분기(§6 ablation) — chunk 단위 동일 적용.
            rs = self.resp_source
            if rs in ("gate_blended", "adaptive_band"):
                r1d = gate_out["resp_blended"]
            elif rs == "com_only":
                r1d = r1d_com
            elif rs == "tv_only":
                r1d = r1d_tv
            elif rs == "mean":
                r1d = 0.5 * (r1d_com + r1d_tv)
            elif rs == "oracle":
                # ★ UPPER-BOUND PROBE: uses GT to select radar, not a deployable model.
                #   chunk l 의 GT 를 F 로 resize → com/tv 1D 각각의 위상불변 |corr| 비교 →
                #   per-sample 더 큰 쪽 1D 선택. (선택은 GT 기반이지만 선택된 1D 자체는
                #   GT-free 추출물 → 이후 spike·Head3 경로는 정상.) 선택은 grad 불필요.
                gt_chunk = _resize_to(F, resp_gt_seq[:, l])  # (B,F)
                with torch.no_grad():
                    # phase_invariant_corr_loss = 1 - |corr| → |corr| = 1 - loss.
                    corr_com = 1.0 - phase_invariant_corr_loss(
                        r1d_com.detach().float(), gt_chunk.float())   # (B,)
                    corr_tv = 1.0 - phase_invariant_corr_loss(
                        r1d_tv.detach().float(), gt_chunk.float())    # (B,)
                    pick_com = (corr_com >= corr_tv)                  # (B,) bool, com 우위
                sel = pick_com.unsqueeze(-1)                          # (B,1)
                r1d = torch.where(sel, r1d_com, r1d_tv)              # (B,F) per-sample 선택
                oracle_picks.append(pick_com)                         # analysis-only
                oracle_corr_com.append(corr_com)                      # analysis-only
                oracle_corr_tv.append(corr_tv)                        # analysis-only
            else:
                raise ValueError(f"bad resp_source {rs}")
            # chunk extent 가중(균등이면 가용=1·pad=0) + pad chunk 0 보장.
            r1d = r1d * g[:, l:l + 1]                         # (B,F)
            per_chunk_1d.append(r1d)
            if self.dual_radar_enabled:                       # 직교 두 레이더 원본 1D 보존(동일 가중)
                per_chunk_com.append(r1d_com * g[:, l:l + 1])
                per_chunk_tv.append(r1d_tv * g[:, l:l + 1])
            if l == L - 1:                                    # 현재-t 진단·게이트 노출
                last_band_out = band_out
                last_gate_out = gate_out

        # 시간순 concat (오래된 chunk → 현재). pad chunk 프레임은 위 g 곱으로 0.
        resp_1d_concat = torch.cat(per_chunk_1d, dim=-1)      # (B, L*F)
        # frame-level 마스크 (pad chunk 의 F 프레임 전부 False).
        frame_mask_concat = seq_mask.unsqueeze(-1).expand(B, L, F).reshape(B, L * F)

        # ★ dual_radar: 직교 두 레이더를 멀티채널로 결합(붕괴 안 함) → Head3 conv1(K→hidden) 학습.
        #   채널 = [α-blended, com, tv] (+ use_complex: |z|=√(com²+tv²), cross=com·tv = 90° quadrature).
        if self.dual_radar_enabled:
            com_cat = torch.cat(per_chunk_com, dim=-1)       # (B, L*F)
            tv_cat = torch.cat(per_chunk_tv, dim=-1)
            chans = [resp_1d_concat, com_cat, tv_cat]
            if self.dual_use_complex:
                mag = torch.sqrt(com_cat ** 2 + tv_cat ** 2 + 1e-8)   # |z|
                cross = com_cat * tv_cat                              # 교차항(위상관계)
                chans += [mag, cross]
            multi = torch.stack(chans, dim=1)                # (B, K, L*F)
            if self.head3_is_ann:
                resp_spike_in = multi                        # (B,K,L*F) continuous
            else:
                Bc, Kc, Tc = multi.shape                     # 채널별 독립 spike 인코딩
                resp_spike_in = self.spike_encoder(
                    multi.reshape(Bc * Kc, Tc)).reshape(Bc, Kc, Tc)   # (B,K,L*F)
        else:
            # ★ E1: ann 면 spike 인코딩 우회(continuous 직통), snn 면 SpikeEncoder1D.
            if self.head3_is_ann:
                resp_spike_in = resp_1d_concat               # (B, L*F) continuous (spike 미경유)
            else:
                resp_spike_in = self.spike_encoder(resp_1d_concat)  # (B, L*F) soft spike
        # ★ motion-conditioned FiLM: motion descriptor → Head3 conv1 변조 (identity-init).
        cond_film = None
        if self.motion_cond is not None:
            mfeat = self._motion_features(rb_seq_com, rb_seq_tv, snr_com, snr_tv, seq_mask)
            cond_film = self.motion_cond(mfeat)
        head3_out = self.head3(resp_spike_in, cond_film=cond_film)  # spike_train(B,L*F), pred_bpm

        out = {
            "resp_blended": resp_1d_concat,                   # (B,L*F)
            "resp_spike": head3_out["spike_train"],           # (B,L*F)
            "pred_bpm": head3_out["pred_bpm"],                # (B,)
            "frame_mask_concat": frame_mask_concat,           # (B,L*F) bool
            "alpha": last_gate_out["alpha"],                  # (B,) 현재-t
            "imputation_mask": last_gate_out["imputation_mask"],
        }
        if oracle and len(oracle_picks) > 0:
            out["oracle_pick_com"] = torch.stack(oracle_picks, dim=1)        # (B,L) bool
            out["oracle_corr_com"] = torch.stack(oracle_corr_com, dim=1)     # (B,L)
            out["oracle_corr_tv"] = torch.stack(oracle_corr_tv, dim=1)       # (B,L)
        # 현재-t band 진단(viz·L_band anchor). concat 전체가 아닌 마지막 chunk 기준.
        bo = last_band_out
        out.update(
            mu_com=bo["mu_com"], w_com=bo["w_com"], mu_tv=bo["mu_tv"], w_tv=bo["w_tv"],
            band_mu_com=bo["mu_prior_com"], band_mu_tv=bo["mu_prior_tv"],
            band_target_com=bo["target_com"], band_target_tv=bo["target_tv"],
            band_conc_com=bo["conc_com"], band_conc_tv=bo["conc_tv"],
            band_w_com=bo["w_prior_com"], band_w_tv=bo["w_prior_tv"],
            band_wtarget_com=bo["wtarget_com"], band_wtarget_tv=bo["wtarget_tv"],
            band_mu_eff_com=bo["mu_com"], band_mu_eff_tv=bo["mu_tv"],
            band_w_eff_com=bo["w_com"], band_w_eff_tv=bo["w_tv"])
        return out

    def forward(self, batch: dict) -> dict:
        if self.reset_each_forward:
            functional.reset_net(self)

        input_spike = batch["input_spike"]                     # (B,L,2,H_t,W)
        seq_mask = batch["seq_mask"]                           # (B,L) bool
        snr_com = batch["snr_com"]                             # (B,L)
        snr_tv = batch["snr_tv"]
        resp_com = batch["resp_radar_com"]                     # (B,T_resp)
        resp_tv = batch["resp_radar_tv"]

        B, L = seq_mask.shape

        # ── Path A: 위치 ──────────────────────────────────────────────────
        win_feat = self._encode_windows(input_spike)          # (B,L,C)
        context = self.temporal(win_feat, seq_mask)           # (B,C) 마지막 t
        logits_loc = self.head1(context)                      # (B,14)
        logits_act = self.head2(context)                      # (B,2) 스캐폴드

        # ── Path B: 호흡 ──────────────────────────────────────────────────
        # 현재 t (마지막 위치) 의 SNR 스칼라.
        snr_com_t = snr_com[:, L - 1]                          # (B,)
        snr_tv_t = snr_tv[:, L - 1]

        # v2: 공유 위치 임베딩 (AdaptiveBinBand + gate 동일 표현). detach 정책은 소비처에서.
        loc_emb_ext = None
        if self.v2_band:
            probs = F.softmax(logits_loc, dim=-1)
            if self.gate.detach_loc:                          # band/gate 공통 detach 정책
                probs = probs.detach()
            loc_emb_ext = self.shared_loc_emb(probs)          # (B, loc_emb_dim)

        diag = {}                                             # 진단(μ,w 등)

        # ── v2.1 longer-context: per-chunk 추출 → 시간순 concat → spike → Head3 ──
        if self.temporal_concat:
            pb = self._path_b_temporal_concat(
                batch, logits_loc, snr_com, snr_tv, seq_mask, loc_emb_ext)
            out = {
                "logits_loc": logits_loc,                     # (B,14)
                "logits_act": logits_act,                     # (B,2) 휴면
                "alpha": pb["alpha"],                         # (B,)
                "resp_blended": pb["resp_blended"],           # (B,L*F)
                "resp_spike": pb["resp_spike"],               # (B,L*F)
                "pred_bpm": pb["pred_bpm"],                   # (B,)
                "imputation_mask": pb["imputation_mask"],     # (B,) bool
                "frame_mask_concat": pb["frame_mask_concat"], # (B,L*F) bool — loss pad 제외
            }
            for k, v in pb.items():
                if k.startswith(("mu_", "w_", "band_", "oracle_")):
                    out[k] = v
            return out

        if self.v2_band:
            # ── v2 Path B: Adaptive Bin-Band → 레이더별 1D → 게이트 융합 ──────
            #   per-bin BPF·정규화된 현재-t 윈도우 (데이터 계약, 아래 docstring).
            assert "resp_bins_com" in batch and "resp_bins_tv" in batch, (
                "v2(adaptive_band.enabled) 는 배치에 resp_bins_com/tv (B,F,361) 필요. "
                "구 파이프라인이면 adaptive_band.enabled=False (v1 폴백).")
            resp_bins_com = batch["resp_bins_com"]            # (B,F,361)
            resp_bins_tv = batch["resp_bins_tv"]
            band_out = self.adaptive_band(loc_emb_ext, resp_bins_com, resp_bins_tv)
            resp_1d_com = band_out["resp_1D_com"]             # (B,F)
            resp_1d_tv = band_out["resp_1D_tv"]
            # mu_*/w_* = viz·평가용 유효 band (hybrid: attention centroid/std; loc_mlp: μ,w).
            diag.update(mu_com=band_out["mu_com"], w_com=band_out["w_com"],
                        mu_tv=band_out["mu_tv"], w_tv=band_out["w_tv"])
            # ★ v2-hybrid: L_band anchor 대상 = **위치 prior**(μ_prior). hybrid 면 prior 가
            #   영역을 맞추도록 anchor(energy attention 이 그 안 정밀 bin 선택). loc_mlp 면
            #   μ_prior=μ 라 종전과 동일. band_mu_*(=anchor 대상, grad), band_target_*(detached).
            diag.update(
                band_mu_com=band_out["mu_prior_com"], band_mu_tv=band_out["mu_prior_tv"],
                band_target_com=band_out["target_com"], band_target_tv=band_out["target_tv"],
                band_conc_com=band_out["conc_com"], band_conc_tv=band_out["conc_tv"])
            # ★ w anchor 용 — w_prior(grad) vs energy-spread 타깃(detached).
            diag.update(
                band_w_com=band_out["w_prior_com"], band_w_tv=band_out["w_prior_tv"],
                band_wtarget_com=band_out["wtarget_com"],
                band_wtarget_tv=band_out["wtarget_tv"])
            # 평가/viz 용 유효 centroid·std (attention 기반) 별도 노출.
            diag.update(
                band_mu_eff_com=band_out["mu_com"], band_mu_eff_tv=band_out["mu_tv"],
                band_w_eff_com=band_out["w_com"], band_w_eff_tv=band_out["w_tv"])

            # 위치조건 게이트 융합 (gate.py 재활용; v2 는 ext loc_emb 주입, snr 토글).
            gate_out = self.gate(snr_com_t, snr_tv_t, logits_loc,
                                 resp_1d_com, resp_1d_tv, loc_emb_ext=loc_emb_ext)
        else:
            # v1 Path B: 데이터가 준 1D resp_radar 를 그대로 사용.
            resp_1d_com, resp_1d_tv = resp_com, resp_tv
            gate_out = self.gate(snr_com_t, snr_tv_t, logits_loc, resp_com, resp_tv)

        imputation_mask = gate_out["imputation_mask"]         # (B,) bool

        # Head3 입력 = resp_source 분기 (§6 ablation 핵심).
        #   gate_blended  : 위치조건 게이트 결합 α·com+(1-α)·tv (제안)
        #   adaptive_band : v2 게이트 결합과 동치(=gate_blended on band 1D). 명시적 별칭.
        #   com_only/tv_only/mean : baseline.
        rs = self.resp_source
        if rs == "oracle":
            # ★ UPPER-BOUND PROBE 는 per-chunk(temporal_concat) 경로에서만 정의.
            raise ValueError(
                "resp_source=oracle 은 temporal_concat(per-chunk) 경로 전용입니다. "
                "단일-chunk 경로(temporal_concat=False)는 oracle 미지원.")
        if rs in ("gate_blended", "adaptive_band"):
            resp_for_head3 = gate_out["resp_blended"]         # (B,F)
        elif rs == "com_only":
            resp_for_head3 = resp_1d_com
        elif rs == "tv_only":
            resp_for_head3 = resp_1d_tv
        elif rs == "mean":
            resp_for_head3 = 0.5 * (resp_1d_com + resp_1d_tv)
        else:
            raise ValueError(f"bad resp_source {rs}")
        resp_blended = resp_for_head3                         # (B,F) 융합 1D

        # imputation: model 은 mask 만 반환, 실제 down-weight 는 loss 가 결정(데이터 무결성).

        # v2: 융합 1D → spike 인코딩(surrogate) → Head3(입력=spike).
        # ★ E1: ann 면 spike 인코딩 우회(continuous 직통).
        if self.head3_is_ann:
            resp_spike_in = resp_blended                      # (B,F) continuous (spike 미경유)
        elif self.v2_spike:
            resp_spike_in = self.spike_encoder(resp_blended)  # (B,F) soft spike ∈[0,1]
        else:
            resp_spike_in = resp_blended                      # v1: Head3 가 내부 인코딩
        head3_out = self.head3(resp_spike_in)                 # spike_train (B,F), pred_bpm (B,)

        out = {
            "logits_loc": logits_loc,                         # (B,14)
            "logits_act": logits_act,                         # (B,2) 휴면
            "alpha": gate_out["alpha"],                       # (B,)
            "resp_blended": resp_blended,                     # (B,F)
            "resp_spike": head3_out["spike_train"],           # (B,F) soft spike ∈[0,1]
            "pred_bpm": head3_out["pred_bpm"],                # (B,)
            "imputation_mask": imputation_mask,               # (B,) bool
        }
        out.update(diag)                                      # v2: mu_com/w_com/mu_tv/w_tv (B,)
        return out
