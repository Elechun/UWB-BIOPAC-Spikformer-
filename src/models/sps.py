"""
SPS — Spiking Patch Splitting (레이더 2D patch embedding).
reference cifar10 `SPS` 포팅 (reference_port_notes §1-1, §3-2, §4 "고쳐 사용").

계약: ARCHITECTURE §3-1 (Path A 위치, SPS 메모리 주의), reference cifar10/model.py::SPS.

변경점(reference → 레이더):
  - in_channels=1 (레이더 1ch). img_size_h=51 (H_t=radar time frames), img_size_w=361 (range bin).
  - DVS 하드코딩 reshape 금지 → cifar10 의 `-1` 동적 reshape 유지.
  - maxpool 횟수 config (`maxpool_count`). 기본 2 (reference, kernel=3,s=2,p=1) → N≈13×91=1183.
    maxpool_count=3 이면 N 더 작아짐(메모리 옵션). N = (H//s)*(W//s), s=2**maxpool_count (floor).
  - RPE conv 유지 (relative position encoding 잔차).
  - backend config 주입.

forward 입력: (snn_T, B, C=1, H=51, W=361).
forward 출력: (snn_T, B, N, embed_dims).  N = H_out * W_out.

NOTE maxpool 위치(reference cifar10): conv2 뒤 maxpool, conv3 뒤 maxpool. 즉 conv0/conv1 은
     full-res. maxpool_count<2 또는 >2 일 때는 conv3 뒤에 추가/생략한다(아래 구현 참조).
     embed_dims=256 기본. spatial 다운샘플은 conv3 이후 단계에서만 일어남.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from spikingjelly.clock_driven.neuron import MultiStepLIFNode
from timm.layers import to_2tuple


class SPS(nn.Module):
    def __init__(self, img_size_h: int = 51, img_size_w: int = 361, patch_size: int = 4,
                 in_channels: int = 1, embed_dims: int = 256, maxpool_count: int = 2,
                 backend: str = "torch", tau: float = 2.0):
        super().__init__()
        self.image_size = [img_size_h, img_size_w]
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size
        self.C = in_channels
        self.embed_dims = embed_dims
        assert 1 <= maxpool_count <= 3, "maxpool_count ∈ {1,2,3} (N 메모리 조절)"
        self.maxpool_count = maxpool_count

        # spatial 다운샘플: MaxPool2d(kernel=3, stride=2, padding=1, ceil_mode=False).
        #   out = floor((in + 2*pad - kernel)/stride + 1) = floor((in+1)/2).
        def _pool_out(n):
            return (n + 2 * 1 - 3) // 2 + 1
        self.H, self.W = img_size_h, img_size_w
        for _ in range(maxpool_count):
            self.H, self.W = _pool_out(self.H), _pool_out(self.W)
        self.num_patches = self.H * self.W
        self._pool_out = _pool_out

        ed = embed_dims
        self.proj_conv = nn.Conv2d(in_channels, ed // 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(ed // 8)
        self.proj_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        self.proj_conv1 = nn.Conv2d(ed // 8, ed // 4, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn1 = nn.BatchNorm2d(ed // 4)
        self.proj_lif1 = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        self.proj_conv2 = nn.Conv2d(ed // 4, ed // 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn2 = nn.BatchNorm2d(ed // 2)
        self.proj_lif2 = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        self.proj_conv3 = nn.Conv2d(ed // 2, ed, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn3 = nn.BatchNorm2d(ed)
        self.proj_lif3 = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

        # maxpool 모듈들 (개수 = maxpool_count). reference: conv2 뒤 1개 + conv3 뒤 1개.
        # 일반화: 다운샘플 단계를 conv2 뒤부터 차례로 배치. extra(>2)는 conv3 뒤에 누적.
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)

        self.rpe_conv = nn.Conv2d(ed, ed, kernel_size=3, stride=1, padding=1, bias=False)
        self.rpe_bn = nn.BatchNorm2d(ed)
        self.rpe_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend=backend)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, B, C=1, H, W)
        T, B, C, H, W = x.shape
        x = self.proj_conv(x.flatten(0, 1))
        x = self.proj_bn(x).reshape(T, B, -1, H, W).contiguous()
        x = self.proj_lif(x).flatten(0, 1).contiguous()

        x = self.proj_conv1(x)
        x = self.proj_bn1(x).reshape(T, B, -1, H, W).contiguous()
        x = self.proj_lif1(x).flatten(0, 1).contiguous()

        x = self.proj_conv2(x)
        x = self.proj_bn2(x).reshape(T, B, -1, H, W).contiguous()
        x = self.proj_lif2(x).flatten(0, 1).contiguous()

        # 다운샘플 단계 1: conv2 뒤 (maxpool_count>=2 일 때만; count==1 이면 conv3 뒤 단일).
        cur_h, cur_w = H, W
        if self.maxpool_count >= 2:
            x = self.maxpool(x)
            cur_h, cur_w = self._pool_out(cur_h), self._pool_out(cur_w)

        x = self.proj_conv3(x)
        x = self.proj_bn3(x).reshape(T, B, -1, cur_h, cur_w).contiguous()
        x = self.proj_lif3(x).flatten(0, 1).contiguous()

        # 다운샘플 나머지: conv3 뒤. count==1 → 1회, count==2 → 1회, count==3 → 2회.
        n_after = self.maxpool_count - (1 if self.maxpool_count >= 2 else 0)
        for _ in range(n_after):
            x = self.maxpool(x)
            cur_h, cur_w = self._pool_out(cur_h), self._pool_out(cur_w)

        # (cur_h, cur_w) == (self.H, self.W) 이어야 함 (pool 다운샘플 누적).
        x_feat = x.reshape(T, B, -1, cur_h, cur_w).contiguous()
        x = self.rpe_conv(x)
        x = self.rpe_bn(x).reshape(T, B, -1, cur_h, cur_w).contiguous()
        x = self.rpe_lif(x)
        x = x + x_feat

        x = x.flatten(-2).transpose(-1, -2)  # (T, B, N, C)
        return x
