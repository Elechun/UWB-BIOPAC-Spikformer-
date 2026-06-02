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

shape 요약 (B=batch, L=temporal_L, H_t=51, W=361, C=embed_dims, T_resp=resp_radar 프레임):
  입력 input_spike (B,L,2,H_t,W) / snr_com,snr_tv (B,L) / seq_mask (B,L) /
       resp_radar_com,resp_radar_tv (B,T_resp).
  공유 Spikformer 는 (B*L) 윈도우를 한 번에 통과(com/tv 각각) → 효율.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from spikingjelly.clock_driven import functional

from .config import ModelConfig
from .gate import ContextAwareGate
from .heads import Head1, Head2, Head3
from .spikformer import Spikformer
from .temporal_transformer import TemporalTransformer


class UWBSNNModel(nn.Module):
    def __init__(self, cfg: ModelConfig, reset_each_forward: bool = True):
        super().__init__()
        self.cfg = cfg
        self.reset_each_forward = reset_each_forward
        bb = cfg.backbone
        C = bb.embed_dims

        # 공유 Spikformer backbone (com/tv 같은 가중치로 각각 통과).
        self.backbone = Spikformer(
            img_size_h=bb.img_size_h, img_size_w=bb.img_size_w, patch_size=bb.patch_size,
            in_channels=bb.in_channels, embed_dims=C, num_heads=bb.num_heads,
            mlp_ratio=bb.mlp_ratio, depths=bb.depths, snn_T=bb.snn_T,
            maxpool_count=bb.maxpool_count, drop_path_rate=bb.drop_path_rate,
            backend=cfg.backend, tau=cfg.tau)

        # 윈도우 com/tv feature 결합.
        self.combine_method = cfg.combine.method
        if self.combine_method == "concat":
            self.combine_proj = nn.Linear(2 * C, C)
        else:
            self.combine_proj = None  # mean

        self.temporal = TemporalTransformer(
            dim=C, n_layers=cfg.temporal.n_layers, n_heads=cfg.temporal.n_heads,
            mlp_ratio=cfg.temporal.mlp_ratio, dropout=cfg.temporal.dropout,
            max_L=cfg.temporal.max_L)

        self.head1 = Head1(C, cfg.num_classes)
        self.head2 = Head2(C, 2)  # 스캐폴드, β=0 휴면

        self.gate = ContextAwareGate(
            num_classes=cfg.num_classes, loc_emb_dim=cfg.gate.loc_emb_dim,
            hidden=cfg.gate.hidden, use_loc=cfg.gate.use_loc, detach_loc=cfg.gate.detach_loc,
            combine_method=cfg.gate.combine_method, imputation_snr=cfg.gate.imputation_snr,
            soft_alpha_tau=cfg.gate.soft_alpha_tau, max_shift=cfg.gate.max_shift)

        self.head3 = Head3(hidden=cfg.head3.hidden, snn_T=bb.snn_T,
                           backend=cfg.backend, tau=cfg.tau)
        # FIX H4: Head3 호흡 입력원 (§6 ablation). gate_blended|com_only|tv_only|mean.
        self.resp_source = cfg.head3.resp_source
        assert self.resp_source in ("gate_blended", "com_only", "tv_only", "mean"), \
            f"bad resp_source {self.resp_source}"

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
        feat_both = self.backbone(torch.cat([com, tv], dim=0))  # (2*B*L, C) 1회 통과
        feat_com, feat_tv = feat_both[: B * L], feat_both[B * L:]
        if self.combine_method == "concat":
            feat = self.combine_proj(torch.cat([feat_com, feat_tv], dim=-1))  # (B*L,C)
        else:
            feat = 0.5 * (feat_com + feat_tv)
        return feat.reshape(B, L, -1)                          # (B,L,C)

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
        gate_out = self.gate(snr_com_t, snr_tv_t, logits_loc, resp_com, resp_tv)
        imputation_mask = gate_out["imputation_mask"]         # (B,) bool

        # FIX H4: Head3 입력 = resp_source 분기 (§6 ablation 핵심).
        #   gate_blended : 위치조건 게이트 결합 α·com+(1-α)·tv (제안, §6(e))  [기본]
        #   com_only     : COM 단독 (§6(a))   — 단일 레이더 baseline
        #   tv_only      : TV 단독  (§6(b))
        #   mean         : 고정 평균 융합 (§6(c))  — 학습 게이트 미사용 baseline
        # 주의: §6(d)SNR-only / (e)위치게이트 ablation 은 gate config(use_loc)로 커버.
        #       resp_source 는 (a)(b)(c) 의 입력원을 분기한다.
        rs = self.resp_source
        if rs == "gate_blended":
            resp_for_head3 = gate_out["resp_blended"]         # (B,T_resp)
        elif rs == "com_only":
            resp_for_head3 = resp_com
        elif rs == "tv_only":
            resp_for_head3 = resp_tv
        elif rs == "mean":
            resp_for_head3 = 0.5 * (resp_com + resp_tv)
        else:
            raise ValueError(f"bad resp_source {rs}")
        resp_blended = resp_for_head3                         # (B,T_resp) Head3 입력

        # imputation: 둘 다 저SNR → resp_blended 를 0(또는 이전 유효) 로 대체 의도.
        # 시퀀스 단일 t 만 보유하므로 v1 은 resp_blended 를 그대로 두되 mask 를 loss/평가에서
        # 활용(저SNR 샘플 down-weight). 이전 윈도우 복원은 temporal feat 기반 후속 과제.
        # (model 은 mask 만 반환, 실제 대체는 loss/평가가 결정 — 데이터 무결성 유지.)

        head3_out = self.head3(resp_blended)                  # spike_train (B,T_resp), pred_bpm (B,)

        return {
            "logits_loc": logits_loc,                         # (B,14)
            "logits_act": logits_act,                         # (B,2) 휴면
            "alpha": gate_out["alpha"],                       # (B,)
            "resp_blended": resp_blended,                     # (B,T_resp)
            "resp_spike": head3_out["spike_train"],           # (B,T_resp) soft spike ∈[0,1]
            "pred_bpm": head3_out["pred_bpm"],                # (B,)
            "imputation_mask": imputation_mask,               # (B,) bool
        }
