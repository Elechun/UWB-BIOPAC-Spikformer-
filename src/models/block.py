"""
SpikformerBlock — reference cifar10 `Block` 포팅 (reference_port_notes §1-5, §4 "그대로 사용").

계약: ARCHITECTURE §3, reference cifar10/model.py::Block.

구조: x = x + attn(x); x = x + mlp(x).
변경점:
  - reference 의 norm1/norm2 (LayerNorm) 는 forward 에서 호출되지 않는 dead code → 제거.
  - backend config 주입.
입력/출력 shape: (T, B, N, C).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .mlp import SpikeMLP
from .ssa import SSA


class SpikformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 qkv_bias: bool = False, qk_scale=None, drop: float = 0.0,
                 attn_drop: float = 0.0, drop_path: float = 0.0, sr_ratio: int = 1,
                 backend: str = "torch", tau: float = 2.0):
        super().__init__()
        self.attn = SSA(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                        attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio,
                        backend=backend, tau=tau)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = SpikeMLP(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop,
                            backend=backend, tau=tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, B, N, C)
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x
