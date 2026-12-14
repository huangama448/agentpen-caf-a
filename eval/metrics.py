"""Shared C-2 metrics and SID-paired statistical tests (NumPy only)."""
from __future__ import annotations
import math
import numpy as np


def _binary(value, name):
    value = np.asarray(value)
    if value.ndim != 1 or not len(value) or not np.isin(value, [0, 1]).all():
        raise ValueError(f"{name} must be a nonempty binary vector")
    return value.astype(np.int64)


def predictions_metrics(labels, predictions):
    y, p = _binary(labels, "labels"), _binary(predictions, "predictions")
    if y.shape != p.shape:
        raise ValueError("Labels and predictions have different lengths")
    tn, fp, fn, tp = np.bincount(2 * y + p, minlength=4).astype(float)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    up = float(p.mean())
    return {"acc": float((tp + tn) / len(y)), "mcc": float((tp * tn - fp * fn) / denominator) if denominator else 0.,
            "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.,
            "predicted_up_ratio": up, "degenerate_warning": up < .15 or up > .85,
            "samples": len(y), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def binary_metrics(labels, probabilities):
    y = _binary(labels, "labels")
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(y), 2) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Expected finite N x 2 probabilities in [0,1]")
    if not np.allclose(p.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError("Probabilities must sum to one")
    return predictions_metrics(y, p.argmax(1))


def class_weights(train_labels):
    import torch
    counts = np.bincount(_binary(train_labels, "train_labels"), minlength=2).astype(float)
    if not counts.all():
        raise ValueError("Training labels contain only one class")
    weights = 1 / counts
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def paired_bootstrap(labels, baseline, candidate, n_bootstrap=1000, seed=2026):
    y, a, b = _binary(labels, "labels"), _binary(baseline, "baseline"), _binary(candidate, "candidate")
    if y.shape != a.shape or y.shape != b.shape or n_bootstrap < 1:
        raise ValueError("Invalid paired vectors or bootstrap count")
    score = lambda x, p: predictions_metrics(x, p)["mcc"]
    observed = score(y, b) - score(y, a)
    rng = np.random.default_rng(seed)
    replicates = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        index = rng.integers(0, len(y), len(y))
        replicates[i] = score(y[index], b[index]) - score(y[index], a[index])
    ci = np.quantile(replicates, [.025, .975]).tolist()
    # Empirical one-sided tail relative to zero, as specified in the course plan.
    p = (1 + int((replicates <= 0).sum())) / (n_bootstrap + 1)
    return {"mcc_delta": observed, "bootstrap_ci95": ci, "bootstrap_one_sided_p": p,
            "bootstrap_p_method": "paired percentile bootstrap: (1+count(delta<=0))/(B+1)",
            "bootstrap_repeats": n_bootstrap, "bootstrap_seed": seed}


def mcnemar(labels, baseline, candidate):
    y, a, b = _binary(labels, "labels"), _binary(baseline, "baseline"), _binary(candidate, "candidate")
    if y.shape != a.shape or y.shape != b.shape:
        raise ValueError("Paired predictions must have equal length")
    losses = int(((a == y) & (b != y)).sum())
    wins = int(((a != y) & (b == y)).sum())
    n, k = losses + wins, min(losses, wins)
    if not n:
        p = 1.
    else:
        # Exact two-sided binomial tail; recurrence in log space avoids huge factorials.
        log_term = -n * math.log(2.)
        log_sum = log_term
        for j in range(1, k + 1):
            log_term += math.log(n - j + 1) - math.log(j)
            log_sum = float(np.logaddexp(log_sum, log_term))
        p = min(1., 2 * math.exp(log_sum))
    return {"mcnemar_baseline_only_correct": losses, "mcnemar_candidate_only_correct": wins,
            "mcnemar_exact_two_sided_p": p}


def align_predictions(baseline, candidate):
    for frame in (baseline, candidate):
        if not {"sid", "y", "prediction"}.issubset(frame) or frame.sid.isna().any() or not frame.sid.is_unique:
            raise ValueError("Prediction files require unique non-null sid, y, prediction")
    if set(baseline.sid) != set(candidate.sid):
        raise ValueError("Prediction cohorts differ")
    a, b = baseline.sort_values("sid").reset_index(drop=True), candidate.sort_values("sid").reset_index(drop=True)
    for key in ("y", "ticker", "T"):
        if key in a and key in b and not np.array_equal(a[key], b[key]):
            raise ValueError(f"Paired {key} differs")
    return a, b


def compare_predictions(baseline, candidate, n_bootstrap=1000, seed=2026):
    a, b = align_predictions(baseline, candidate)
    return {**paired_bootstrap(a.y, a.prediction, b.prediction, n_bootstrap, seed),
            **mcnemar(a.y, a.prediction, b.prediction), "samples": len(a)}


def majority_vote(frames):
    if not frames or len(frames) % 2 == 0:
        raise ValueError("Majority voting requires an odd nonzero number of runs")
    first = frames[0].sort_values("sid").reset_index(drop=True)
    aligned = [align_predictions(first, f)[1] for f in frames]
    out = first[[c for c in ("sid", "ticker", "T", "y") if c in first]].copy()
    out["prediction"] = (np.stack([_binary(f.prediction, "prediction") for f in aligned]).sum(0) > len(frames) // 2).astype(int)
    return out
