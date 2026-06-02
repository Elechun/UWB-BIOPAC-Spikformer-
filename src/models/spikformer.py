"""
Spikformer — 공유 SNN backbone. reference cifar10 `Spikformer` 포팅
(reference_port_notes §1-6/7, §3-5, §4 "고쳐 사용").

계약: ARCHITECTURE §3-1 (Path A: in_channels=1 공유 Spikformer, com/tv 각각 통과,
      head 제거 — Temporal 뒤에서 분류).

변경점(reference → 본 프로젝트):
  - head 제거. forward 가 분류 logits 가 아니라 윈도우 feature (B, embed_dims) 반환.
  - depths/num_heads/mlp_ratio 는 스칼라 (reference cifar10 도 스칼라 사용).
  - SNN T-repeat: 입력 한 장의 2D map (B,1,H,W) 를 내부에서 snn_T 회 repeat (rate coding).
    인코딩(데이터 단 delta/threshold) ≠ snn_T (모델 LIF 시뮬 스텝). 혼용 금지.
  - backend config 주입 (reference 'cupy' 하드코딩 대체).

forward 입력: (B, C=1, H=51, W=361)  ← 한 윈도우(com 또는 tv)의 인코딩된 2D map.
forward 출력: (B, embed_dims)         ← forward_features 의 N평균(mean(2)) 후 T평균(mean(0)).

상태: LIF 막전위는 forward 간 누적되므로 **호출 측(UWBSNNModel.forward 시작)에서
      functional.reset_net 필수**. 본 클래스는 reset 안 함(공유 backbone 을 com/tv 두 번
      통과시키는 동안 같은 막전위 컨텍스트를 쓰지 않도록 호출 순서 주의 — model.py 참조).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from timm.layers import trunc_normal_

from .block import SpikformerBlock
from .sps import SPS


class Spikformer(nn.Module):
    def __init__(self,
                 img_size_h: int = 51, img_size_w: int = 361, patch_size: int = 4,
                 in_channels: int = 1, embed_dims: int = 256, num_heads: int = 8,
                 mlp_ratio: float = 4.0, qkv_bias: bool = False, qk_scale=None,
                 drop_rate: float = 0.0, attn_drop_rate: float = 0.0, drop_path_rate: float = 0.0,
                 depths: int = 2, sr_ratio: int = 1, snn_T: int = 4,
                 maxpool_count: int = 2, backend: str = "torch", tau: float = 2.0):
        super().__init__()
        self.snn_T = snn_T  # SNN(LIF) 시뮬 스텝 (≠ radar_frames, ≠ temporal_L)
        self.embed_dims = embed_dims
        self.depths = depths

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depths)]

        self.patch_embed = SPS(img_size_h=img_size_h, img_size_w=img_size_w,
                               patch_size=patch_size, in_channels=in_channels,
                               embed_dims=embed_dims, maxpool_count=maxpool_count,
                               backend=backend, tau=tau)

        self.block = nn.ModuleList([
            SpikformerBlock(dim=embed_dims, num_heads=num_heads, mlp_ratio=mlp_ratio,
                            qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate,
                            attn_drop=attn_drop_rate, drop_path=dpr[j], sr_ratio=sr_ratio,
                            backend=backend, tau=tau)
            for j in range(depths)])

        self.num_patches = self.patch_embed.num_patches
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, B, C=1, H, W)
        x = self.patch_embed(x)             # (T, B, N, C)
        for blk in self.block:
            x = blk(x)
        return x.mean(2)                    # N 평균 → (T, B, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C=1, H, W) — 한 윈도우 2D map
        x = x.unsqueeze(0).repeat(self.snn_T, 1, 1, 1, 1)   # (snn_T, B, C, H, W) rate-coding repeat
        x = self.forward_features(x)        # (snn_T, B, C)
        x = x.mean(0)                       # T 평균 → (B, C)
        return x
