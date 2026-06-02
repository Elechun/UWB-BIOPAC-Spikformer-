"""
SSA — Spike Self-Attention. reference cifar10 `SSA` 포팅 (reference_port_notes §1-2, §4 "고쳐 사용").

계약: ARCHITECTURE §3, reference cifar10/model.py::SSA.

핵심(reference 유지):
  - scale = 0.125 상수 (d_head 무관, NOT 1/sqrt(d)).
  - attn = Q @ K^T * scale (softmax 없음), x = attn @ V.
  - attn_lif v_threshold=0.5 (더 희소).
  - Q/K/V/proj = Linear+BN1d+LIF.
변경점: backend 하드코딩('cupy') 제거 → config 주입.

메모리 주의: N≈1183(레이더)일 때 attn (T,B,heads,N,N) → O(N²). num_heads/embed_dims 로 조절.
입력/출력 shape: (T, B, N, C).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from spikingjelly.clock_driven.neuron import MultiStepLIFNode


class SSA(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False,
                 qk_scale=None, attn_drop: float = 0.0, proj_drop: float = 0.0,
                 sr_ratio: int = 1, backend: str = "torch", tau: float = 2.0):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125  # reference 상수 (d_head 무관). 변경 금지.

        self.q_linear = nn.Linear(dim, dim)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        self.k_linear = nn.Linear(dim, dim)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        self.v_linear = nn.Linear(dim, dim)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        # attn_lif: v_threshold=0.5 유지 (어텐션 맵 희소화, reference 동일).
        self.attn_lif = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=True, backend=backend)

        self.proj_linear = nn.Linear(dim, dim)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, B, N, C)
        T, B, N, C = x.shape
        x_for_qkv = x.flatten(0, 1)  # (TB, N, C)

        q_linear_out = self.q_linear(x_for_qkv)
        q_linear_out = self.q_bn(q_linear_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        q_linear_out = self.q_lif(q_linear_out)
        q = q_linear_out.reshape(T, B, N, self.num_heads, C // self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        k_linear_out = self.k_linear(x_for_qkv)
        k_linear_out = self.k_bn(k_linear_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        k_linear_out = self.k_lif(k_linear_out)
        k = k_linear_out.reshape(T, B, N, self.num_heads, C // self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        v_linear_out = self.v_linear(x_for_qkv)
        v_linear_out = self.v_bn(v_linear_out.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        v_linear_out = self.v_lif(v_linear_out)
        v = v_linear_out.reshape(T, B, N, self.num_heads, C // self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (T,B,heads,N,N) — O(N²) 메모리 핫스팟
        x = attn @ v
        x = x.transpose(2, 3).reshape(T, B, N, C).contiguous()
        x = self.attn_lif(x)
        x = x.flatten(0, 1)
        x = self.proj_lif(self.proj_bn(self.proj_linear(x).transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C))
        return x
