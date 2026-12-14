"""Shared handwritten cross-attention required by course-plan section 8.3.

B2/B3 and C's CAF must use this exact implementation. State-dict names match
torch.nn.MultiheadAttention to support direct numerical parity tests.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SharedCrossAttention(nn.Module):
    def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, query: Tensor, key: Tensor, value: Tensor,
                key_padding_mask: Tensor | None = None, need_weights: bool = True,
                average_attn_weights: bool = False,
                log_reliability: Tensor | None = None,
                value_delta: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        batch, q_len, dim = query.shape
        k_len = key.shape[1]
        if dim != self.embed_dim or key.shape != value.shape or key.shape[0] != batch or k_len == 0:
            raise ValueError("Incompatible cross-attention inputs")
        projections = [F.linear(x, w, b) for x, w, b in zip(
            (query, key, value), self.in_proj_weight.chunk(3, 0), self.in_proj_bias.chunk(3, 0))]
        q, k, v = projections
        if value_delta is not None:
            if value_delta.shape != v.shape:
                raise ValueError("CAF reading delta must be [batch,K,128]")
            v = v + value_delta
        q = q.reshape(batch, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, k_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if log_reliability is not None:
            if log_reliability.shape != (batch, self.num_heads, 1, k_len):
                raise ValueError("CAF log reliability must be [batch,H,1,K]")
            scores = scores + log_reliability
        empty = torch.zeros(batch, dtype=torch.bool, device=query.device)
        if key_padding_mask is not None:
            if key_padding_mask.shape != (batch, k_len) or key_padding_mask.dtype != torch.bool:
                raise ValueError("key_padding_mask must be boolean [batch,K], True means padding")
            empty = key_padding_mask.all(1)
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], -torch.inf)
            scores = scores.masked_fill(empty[:, None, None, None], 0)
        weights = scores.softmax(-1).masked_fill(empty[:, None, None, None], 0)
        weights = self.dropout(weights)
        combined = (weights @ v).transpose(1, 2).reshape(batch, q_len, dim)
        output = self.out_proj(combined).masked_fill(empty[:, None, None], 0)
        if not need_weights:
            return output, None
        return output, weights.mean(1) if average_attn_weights else weights
