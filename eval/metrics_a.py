"""A's standalone metrics; C owns the final shared metrics.py."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef


def binary_metrics(labels, probabilities) -> dict:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if labels.size == 0 or probabilities.shape != (labels.size, 2):
        raise ValueError("Expected nonempty labels and N x 2 probabilities")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(probabilities).all():
        raise ValueError("Invalid labels/probabilities")
    if (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError("Probabilities must be normalized")
    predictions = probabilities.argmax(1)
    up_ratio = float(predictions.mean())
    return {"acc": float(accuracy_score(labels, predictions)),
            "mcc": float(matthews_corrcoef(labels, predictions)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "predicted_up_ratio": up_ratio,
            "degenerate_warning": up_ratio > 0.85 or up_ratio < 0.15,
            "samples": len(labels)}


def class_weights(train_labels) -> torch.Tensor:
    labels = np.asarray(train_labels, dtype=int)
    if labels.size == 0 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Require nonempty binary training labels")
    counts = np.bincount(labels, minlength=2).astype(float)
    if (counts == 0).any():
        raise ValueError("Training set contains only one class; investigate sample construction")
    inverse = 1 / counts
    return torch.tensor(inverse / inverse.mean(), dtype=torch.float32)
