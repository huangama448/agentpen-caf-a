"""Plan section 14 fallback: reconstruct observed daily directions in the window.

This head is used only in the training loss. Next-day labels never enter it.
The wrapper leaves inference logits and the underlying backbone unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence


class DailyDirectionAuxiliary(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.daily_head = nn.Linear(backbone.gru.hidden_size, 2)
        self.daily_states = None
        self.time_mask = None
        self.backbone.gru.register_forward_hook(self._capture)

    def _capture(self, module, args, output):
        states = output[0]
        if self.training and isinstance(states, PackedSequence):
            steps = self.time_mask.shape[1]
            states, _ = pad_packed_sequence(states, batch_first=True, total_length=steps)
        self.daily_states = states if self.training else None

    def forward(self, *args, **kwargs):
        self.time_mask = kwargs.get('time_mask') if self.training else None
        return self.backbone(*args, **kwargs)

    def auxiliary_loss(self, price, auxiliary_y=None, auxiliary_mask=None):
        if self.daily_states is None:
            raise RuntimeError("Run a training forward pass before the daily auxiliary loss")
        # price[t,0] is adjusted-close(t)/adjusted-close(t-1)-1, already observed.
        if self.time_mask is not None:
            if auxiliary_y is None or auxiliary_mask is None:
                raise ValueError('Calendar-aligned inputs require explicit historical auxiliary targets/mask')
            valid = self.time_mask.bool()
            expected = valid.clone()
            expected.scatter_(1, (valid.sum(1)-1).unsqueeze(1), False)
            if auxiliary_mask.shape != valid.shape or not torch.equal(auxiliary_mask.bool(), expected):
                raise ValueError('Auxiliary mask must exclude main prediction step and padding')
        elif auxiliary_y is not None or auxiliary_mask is not None:
            raise ValueError('Explicit auxiliary targets require time_mask')
        target = (price[..., 0] > 0).long() if auxiliary_y is None else auxiliary_y.long()
        scores = self.daily_head(self.daily_states)
        if scores.shape[:2] != target.shape:
            raise ValueError("Auxiliary states and five observed price days differ")
        if auxiliary_mask is not None:
            selected = auxiliary_mask.bool()
            if not selected.any():
                return scores.sum() * 0.
            return F.cross_entropy(scores[selected], target[selected])
        return F.cross_entropy(scores.reshape(-1, 2), target.reshape(-1))
