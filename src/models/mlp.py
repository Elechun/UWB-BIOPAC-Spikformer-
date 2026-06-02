"""
SpikeMLP — reference cifar10 `MLP` 그대로 포팅 (reference_port_notes §1-4, §4 "그대로 사용").

계약: ARCHITECTURE §3 (Spikformer backbone), reference cifar10/model.py::MLP.

구조: fc1_linear(C→C*r) → BN1d → LIF → fc2_linear(C*r→C) → BN1d → LIF.
변경점: backend 하드코딩('cupy') 제거 → config 주입(`backend`).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from spikingjelly.clock_driven.neuron import MultiStepLIFNode


class SpikeMLP(nn.Module):
    """
    Spike MLP. 입력/출력 shape 동일: (T, B, N, C).

    Args:
        in_features  : C (embed_dims).
        hidden_features : 기본 = in_features (Block 에서 mlp_ratio 적용해 전달).
        backend : LIF backend ('torch' | 'cupy'). config 주입. (reference 'cupy' 하드코딩 대체)
        tau     : LIF 막전위 감쇠 상수 (2.0).
    """

    def __init__(self, in_features: int, hidden_features: int = None,
                 out_features: int = None, drop: float = 0.0,
                 backend: str = "torch", tau: float = 2.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1_linear = nn.Linear(in_features, hidden_features)
        self.fc1_bn = nn.BatchNorm1d(hidden_features)
        self.fc1_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        self.fc2_linear = nn.Linear(hidden_features, out_features)
        self.fc2_bn = nn.BatchNorm1d(out_features)
        self.fc2_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, B, N, C)
        T, B, N, C = x.shape
        x_ = x.flatten(0, 1)                                   # (TB, N, C)
        x = self.fc1_linear(x_)
        x = self.fc1_bn(x.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, self.c_hidden).contiguous()
        x = self.fc1_lif(x)

        x = self.fc2_linear(x.flatten(0, 1))
        x = self.fc2_bn(x.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        x = self.fc2_lif(x)
        return x
