"""Optional valid-step masking for StockNet calendar windows; no parameters."""
import torch
from torch.nn.utils.rnn import pack_padded_sequence


def checked_time_mask(sequence, time_mask):
    if time_mask is None:
        return None
    if time_mask.shape != sequence.shape[:2] or not torch.all((time_mask == 0) | (time_mask == 1)):
        raise ValueError('time_mask must be binary [batch,steps]')
    mask = time_mask.bool()
    if not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError('time_mask must be a nonempty valid prefix followed by padding')
    return mask


def recurrent_state(gru, sequence, time_mask=None):
    mask = checked_time_mask(sequence, time_mask)
    if mask is None or mask.all():
        _, state = gru(sequence)
    else:
        lengths = mask.sum(1).cpu()
        packed = pack_padded_sequence(sequence, lengths, batch_first=True, enforce_sorted=False)
        _, state = gru(packed)
    return state[-1]
