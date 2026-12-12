"""Plan section 14 fallback: reconstruct observed daily directions in the window.

This head is used only in the training loss. Next-day labels never enter it.
The wrapper leaves inference logits and the underlying backbone unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F


class DailyDirectionAuxiliary(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.daily_head = nn.Linear(backbone.gru.hidden_size, 2)
        self.daily_states = None
        self.backbone.gru.register_forward_hook(self._capture)

    def _capture(self, module, args, output):
        self.daily_states = output[0] if self.training else None

    def forward(self, *args, **kwargs):
        return self.backbone(*args, **kwargs)

    def auxiliary_loss(self, price):
        if self.daily_states is None:
            raise RuntimeError("Run a training forward pass before the daily auxiliary loss")
        # price[t,0] is adjusted-close(t)/adjusted-close(t-1)-1, already observed.
        target = (price[..., 0] > 0).long()
        scores = self.daily_head(self.daily_states)
        if scores.shape[:2] != target.shape:
            raise ValueError("Auxiliary states and five observed price days differ")
        return F.cross_entropy(scores.reshape(-1, 2), target.reshape(-1))
