"""C-5: reliability and reading selection on A's shared attention.

Current B/C contract: gate input is c[4]; called/source are NOT model inputs.
The directional vector has already been resolved to Q1 (with P0 fallback).
"""
from __future__ import annotations
import math

import torch
from torch import nn
from torch.nn import functional as F
from .backbone import AgentPENLite, ModelOutput


def backbone_kwargs(backbone):
    return dict(embedding_dim=backbone.embedding_dim, hidden_dim=backbone.hidden_dim,
                num_heads=backbone.attention.num_heads, lookback=backbone.lookback,
                attention_dropout=backbone.attention.dropout.p,
                classifier_dropout=backbone.classifier[2].p)


class CAF(AgentPENLite):
    def __init__(self, backbone=None, reliability=True, reading=True,
                 complexity_components=(0, 1, 2, 3), fixed_alpha=None, **kwargs):
        super().__init__(**(backbone_kwargs(backbone) if backbone is not None else kwargs))
        if backbone is not None:
            self.load_state_dict(backbone.state_dict(), strict=True)
        self.use_reliability, self.use_reading = reliability, reading
        self.fixed_alpha = fixed_alpha
        if fixed_alpha is not None and not 0 <= fixed_alpha <= 1:
            raise ValueError("fixed_alpha must be in [0,1]")
        self.register_buffer("component_mask", torch.tensor([float(i in complexity_components) for i in range(4)]))
        self.reliability_mlp = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, self.attention.num_heads))
        nn.init.zeros_(self.reliability_mlp[-1].weight)
        nn.init.constant_(self.reliability_mlp[-1].bias, math.log(math.expm1(1.)))
        self.reading_gate = nn.Linear(4, 1)
        nn.init.zeros_(self.reading_gate.weight)
        nn.init.constant_(self.reading_gate.bias, -3.)
        self.direction_projection = nn.Linear(3, self.hidden_dim, bias=False)
        # The plan leaves W_delta initialization unspecified. A small nonzero
        # residual preserves near-neutral initialization and gate gradients.
        nn.init.normal_(self.direction_projection.weight, std=.01)

    def controls(self, complexity, direction, valid):
        expected = (*valid.shape, 4)
        if complexity is None or complexity.shape != expected:
            raise ValueError(f"complexity must have shape {expected}")
        c = complexity.float().masked_fill(~valid.unsqueeze(-1), 0) * self.component_mask
        if not torch.isfinite(c).all():
            raise ValueError("Non-finite active complexity")
        r = F.softplus(self.reliability_mlp(c)) + 1e-4
        alpha = self.reading_gate(c).sigmoid()
        if self.fixed_alpha is not None:
            alpha = torch.full_like(alpha, self.fixed_alpha)
        delta = None
        if self.use_reading:
            if direction is None or direction.shape != (*valid.shape, 3):
                raise ValueError("direction must have shape [batch,K,3]")
            safe = direction.float().masked_fill(~valid.unsqueeze(-1), 0)
            if not torch.isfinite(safe).all():
                raise ValueError("Non-finite active direction")
            delta = alpha * self.direction_projection(safe)
        return r, alpha, delta

    def attend(self, pe, ce, valid, need_weights=False, complexity=None, direction=None, **kwargs):
        if not self.use_reliability and not self.use_reading:
            return super().attend(pe, ce, valid, need_weights=need_weights)
        r, _, delta = self.controls(complexity, direction, valid)
        log_r = r.log().permute(0, 2, 1).unsqueeze(2) if self.use_reliability else None
        return self.attention(pe, ce, ce, key_padding_mask=~valid,
                              log_reliability=log_r, value_delta=delta,
                              need_weights=need_weights, average_attn_weights=False)

    def forward(self, price, embeddings, day_idx, mask, return_details=False,
                complexity=None, direction=None, time_mask=None, **kwargs):
        output = super().forward(price, embeddings, day_idx, mask, return_details=return_details,
                                 complexity=complexity, direction=direction, time_mask=time_mask, **kwargs)
        if return_details and (self.use_reliability or self.use_reading):
            r, alpha, _ = self.controls(complexity, direction, mask.bool())
            output.reliability = r.masked_fill(~mask.bool().unsqueeze(-1), 0)
            output.reading_gate = alpha.squeeze(-1).masked_fill(~mask.bool(), 0)
        return output


def build_model(backbone, config):
    return CAF(backbone=backbone, reliability=config.get("reliability", True),
               reading=config.get("reading", True), fixed_alpha=config.get("fixed_alpha"),
               complexity_components=config.get("complexity_components", [0, 1, 2, 3]))
