"""B6/B7 feature concatenation, algebraically split to share baseline weights."""
from __future__ import annotations
from torch import nn
import torch
from .backbone import AgentPENLite, ModelOutput
from .caf import backbone_kwargs
from .temporal import checked_time_mask


class FeatureConcat(AgentPENLite):
    def __init__(self, backbone, use_complexity=False, use_direction=False):
        super().__init__(**backbone_kwargs(backbone))
        self.load_state_dict(backbone.state_dict(), strict=True)
        self.use_complexity, self.use_direction = use_complexity, use_direction
        dim = 4 * use_complexity + 3 * use_direction
        if not dim:
            raise ValueError("At least one extra feature is required")
        # [E;c;delta]W+b == EW_E+b + [c;delta]W_extra.
        self.extra_projection = nn.Linear(dim, self.hidden_dim, bias=False)
        nn.init.zeros_(self.extra_projection.weight)

    def forward(self, price, embeddings, day_idx, mask, return_details=False,
                complexity=None, direction=None, time_mask=None, **kwargs):
        time_mask = checked_time_mask(price, time_mask)
        if time_mask is not None:
            price = price.masked_fill(~time_mask.unsqueeze(-1), 0)
        pe, ce, valid = self.encode_inputs(price, embeddings, day_idx, mask)
        parts = []
        for enabled, value, dim in ((self.use_complexity, complexity, 4), (self.use_direction, direction, 3)):
            if enabled:
                if value is None or value.shape != (*mask.shape, dim):
                    raise ValueError("Missing or malformed concatenated features")
                parts.append(value.float().masked_fill(~valid.unsqueeze(-1), 0))
        ce = ce + self.extra_projection(torch.cat(parts, -1))
        context, weights = self.attend(pe, ce, valid, need_weights=return_details)
        fused = self.fusion_norm(pe + context)
        if time_mask is not None:
            fused = fused.masked_fill(~time_mask.unsqueeze(-1), 0)
            if weights is not None:
                weights = weights.masked_fill(~time_mask[:, None, :, None], 0)
        logits = self.classify(fused, time_mask)
        return ModelOutput(logits, weights, fused) if return_details else logits
