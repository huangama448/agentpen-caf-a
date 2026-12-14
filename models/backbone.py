"""AgentPEN-Lite, exactly scheme section 6.2 (not the original CVAE)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .attention import SharedCrossAttention
from .temporal import checked_time_mask, recurrent_state


@dataclass
class ModelOutput:
    logits: Tensor
    attention: Tensor | None = None  # batch x heads x five price days x ten news
    fused: Tensor | None = None


class AgentPENLite(nn.Module):
    """Frozen external GTE features -> MHA -> residual/LN -> GRU -> MLP.

    C can override ``attend`` to insert CAF and reuse all other parameters.
    Default forward returns logits for CrossEntropyLoss (do not softmax first).
    ``return_details=True`` also exposes attention and fused representations.
    """

    def __init__(self, embedding_dim: int = 1024, hidden_dim: int = 128,
                 num_heads: int = 4, lookback: int = 5,
                 attention_dropout: float = 0.1, classifier_dropout: float = 0.2):
        super().__init__()
        self.lookback = lookback
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.price_projection = nn.Linear(3, hidden_dim)
        self.text_projection = nn.Linear(embedding_dim, hidden_dim)
        self.day_embedding = nn.Embedding(lookback, hidden_dim)
        self.attention = SharedCrossAttention(hidden_dim, num_heads, dropout=attention_dropout)
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU(),
                                        nn.Dropout(classifier_dropout), nn.Linear(64, 2))

    def encode_inputs(self, price: Tensor, embeddings: Tensor,
                      day_idx: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if price.ndim != 3 or price.shape[1:] != (self.lookback, 3):
            raise ValueError(f"price must have shape [batch,{self.lookback},3]")
        if embeddings.ndim != 3 or embeddings.shape[0] != price.shape[0] or embeddings.shape[-1] != self.embedding_dim:
            raise ValueError(f"embeddings must have shape [batch,K,{self.embedding_dim}]")
        if day_idx.shape != embeddings.shape[:2] or mask.shape != day_idx.shape:
            raise ValueError("day_idx and mask must have shape [batch,K]")
        if embeddings.shape[1] == 0:
            raise ValueError("Provide K padded slots, not a length-zero news axis")
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("mask must contain only 0/1")
        valid = mask.bool()
        if torch.any((day_idx[valid] < 0) | (day_idx[valid] >= self.lookback)):
            raise ValueError("Active news has out-of-range day_idx")
        safe_embeddings = embeddings.masked_fill(~valid.unsqueeze(-1), 0)
        safe_days = day_idx.long().masked_fill(~valid, 0)
        pe = self.price_projection(price.float())
        ce = self.text_projection(safe_embeddings.float()) + self.day_embedding(safe_days)
        return pe, ce, valid

    def attend(self, pe: Tensor, ce: Tensor, valid: Tensor,
               need_weights: bool = False, **kwargs) -> tuple[Tensor, Tensor | None]:
        # Shared implementation handles entirely padded rows without softmax NaN.
        output, weights = self.attention(pe, ce, ce, key_padding_mask=~valid,
                                          need_weights=need_weights,
                                          average_attn_weights=False)
        return output, weights

    def classify(self, fused: Tensor, time_mask=None) -> Tensor:
        return self.classifier(recurrent_state(self.gru, fused, time_mask))

    def forward(self, price: Tensor, embeddings: Tensor, day_idx: Tensor, mask: Tensor,
                return_details: bool = False, time_mask=None, **kwargs) -> Tensor | ModelOutput:
        time_mask = checked_time_mask(price, time_mask)
        if time_mask is not None:
            price = price.masked_fill(~time_mask.unsqueeze(-1), 0)
        pe, ce, valid = self.encode_inputs(price, embeddings, day_idx, mask)
        context, weights = self.attend(pe, ce, valid, need_weights=return_details, **kwargs)
        fused = self.fusion_norm(pe + context)
        if time_mask is not None:
            fused = fused.masked_fill(~time_mask.unsqueeze(-1), 0)
            if weights is not None:
                weights = weights.masked_fill(~time_mask[:, None, :, None], 0)
        logits = self.classify(fused, time_mask)
        if return_details:
            return ModelOutput(logits, weights, fused)
        return logits
