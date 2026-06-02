"""
TemporalTransformer — ANN causal self-attention over L 윈도우 feature.
신규 구현 (reference 없음; reference_port_notes §4 "신규 구현").

계약: ARCHITECTURE §3 / §3-1 (Temporal Transformer: causal, seq_mask 반영, positional enc,
      출력 마지막 위치 context_t). PDF Temporal 3절.

설계 결정(§3-1 미명시 → 구현자 합리 기본, 근거 docstring):
  - n_layers=2 기본 (L 작음(2~5) → 깊이 불필요, 과적합 방지). config.
  - n_heads=4 기본 (embed_dims=256 → head_dim 64). config.
  - 표준 ANN MHSA (PreLN) + FFN. SNN 아님 (Spikformer 출력 feat 은 이미 연속값 T평균).
  - positional encoding = learnable (최대 길이 max_L=5; L 스윕 {2..5} 모두 커버).
  - causal mask: 위치 i 는 j<=i 만 본다 (미래 차단). seq_mask(pad 윈도우)도 key 로 무시.
  - 두 마스크 결합: attn_mask[i,j] = (j<=i) AND seq_mask[j]. 단, 한 행이 전부 막히는
    경우 방지 위해 자기 자신(i==j)은 항상 허용(diagonal 보존) → NaN softmax 방지.

입력: x (B, L, C), seq_mask (B, L) bool (True=유효 윈도우).
출력: context (B, C) — 마지막 위치(t=L-1)의 표현.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TemporalTransformer(nn.Module):
    def __init__(self, dim: int, n_layers: int = 2, n_heads: int = 4,
                 mlp_ratio: float = 2.0, dropout: float = 0.0, max_L: int = 5):
        super().__init__()
        self.dim = dim
        self.max_L = max_L
        self.pos_embed = nn.Parameter(torch.zeros(1, max_L, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

    def _build_attn_mask(self, L: int, seq_mask: torch.Tensor) -> torch.Tensor:
        """
        per-batch causal + seq_mask 결합 float mask (B*nhead 형태 대신 (B,L,L) → encoder 가
        broadcast). attn_mask[b,i,j] = -inf if (j>i) or (seq_mask[b,j]==False), else 0.
        **diagonal(i==j) 은 항상 0** 으로 강제 → 행 전체 -inf(=NaN softmax) 방지.
        (pad 위치 query 의 출력은 어차피 버려짐. 마지막 t 만 사용.)
        nn.TransformerEncoder 의 NaN 전파(fast-path) 회피 위해 key_padding_mask 대신
        이 통합 attn_mask 만 사용.
        """
        device = seq_mask.device
        B = seq_mask.shape[0]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)  # (L,L) future
        # key pad: (B,1,L) True=무시
        key_pad = (~seq_mask).view(B, 1, L)
        block = causal.view(1, L, L) | key_pad                       # (B,L,L) True=막힘
        # diagonal 보존 (자기참조 항상 허용)
        eye = torch.eye(L, dtype=torch.bool, device=device).view(1, L, L)
        block = block & (~eye)
        attn_mask = torch.zeros(B, L, L, dtype=torch.float32, device=device)
        attn_mask.masked_fill_(block, float("-inf"))
        return attn_mask  # (B, L, L)

    def forward(self, x: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C), seq_mask: (B, L) bool
        B, L, C = x.shape
        assert L <= self.max_L, f"L={L} > max_L={self.max_L}"
        x = x + self.pos_embed[:, :L, :]
        attn_mask = self._build_attn_mask(L, seq_mask)               # (B,L,L)
        # nn.TransformerEncoder 는 (B*nhead, L, L) 또는 (L,L) attn_mask 기대 → head 차원 확장.
        nhead = self.encoder.layers[0].self_attn.num_heads
        attn_mask = attn_mask.repeat_interleave(nhead, dim=0)        # (B*nhead, L, L)
        out = self.encoder(x, mask=attn_mask)
        return out[:, L - 1, :]  # 마지막 위치 context_t → (B, C)
