"""Member A owns B0/B1 and B2/B3/B5 model dispatch.

B3/B5 use the same network as B2; their data selection is in build_dataset.py.
B4 belongs to B; B6/B7 and CAF belong to C and are deliberately not invented.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from .backbone import AgentPENLite, ModelOutput
from .temporal import checked_time_mask, recurrent_state


class MajorityBaseline:
    def fit(self, train_labels) -> "MajorityBaseline":
        labels = np.asarray(train_labels, dtype=np.int64)
        if labels.size == 0 or not np.isin(labels, [0, 1]).all():
            raise ValueError("B0 requires nonempty binary training labels")
        counts = np.bincount(labels, minlength=2)
        self.majority_class = int(counts.argmax())  # exact tie -> class 0
        return self

    def predict_proba(self, count: int) -> np.ndarray:
        if not hasattr(self, "majority_class"):
            raise RuntimeError("Call fit on training labels first")
        probabilities = np.zeros((count, 2), dtype=np.float32)
        probabilities[:, self.majority_class] = 1
        return probabilities


class PriceOnly(nn.Module):
    """B1: Pe -> GRU -> classifier; no news attention or fusion LayerNorm."""
    def __init__(self, hidden_dim=128, classifier_dropout=0.2, **kwargs):
        super().__init__()
        self.price_projection = nn.Linear(3, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU(),
                                        nn.Dropout(classifier_dropout), nn.Linear(64, 2))

    def forward(self, price: Tensor, embeddings=None, day_idx=None, mask=None,
                return_details: bool = False, time_mask=None, **kwargs):
        time_mask = checked_time_mask(price, time_mask)
        if time_mask is not None:
            price = price.masked_fill(~time_mask.unsqueeze(-1), 0)
        encoded = self.price_projection(price.float())
        if time_mask is not None:
            encoded = encoded.masked_fill(~time_mask.unsqueeze(-1), 0)
        logits = self.classifier(recurrent_state(self.gru, encoded, time_mask))
        return ModelOutput(logits, fused=encoded) if return_details else logits


def make_model(name: str, **kwargs) -> nn.Module:
    name = name.upper()
    if name == "B1":
        return PriceOnly(**kwargs)
    if name in {"B2", "B3", "B5", "AGENTPEN-LITE"}:
        return AgentPENLite(**kwargs)
    raise ValueError(f"{name} is not A's trainable model (B0 uses MajorityBaseline)")
