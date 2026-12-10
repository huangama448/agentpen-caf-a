"""Scheme A-14: paired CAF@B3 vs B3 MCC bootstrap, 1000 resamples.

Takes prediction files only; checks exact SID, label, date and stock alignment.
Run once for seed 0, and separately for three-seed majority-vote predictions.
C can additionally use its shared significance implementation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import matthews_corrcoef
from data.build_dataset import write_json


def align(base: pd.DataFrame, caf: pd.DataFrame) -> pd.DataFrame:
    required = {"sid", "ticker", "T", "y", "prediction"}
    for frame in (base, caf):
        if not required.issubset(frame) or frame.sid.duplicated().any():
            raise ValueError("Prediction CSV requires unique sid, ticker, T, y, prediction")
        if not np.isin(frame.y, [0, 1]).all() or not np.isin(frame.prediction, [0, 1]).all():
            raise ValueError("Labels/predictions must be binary")
    if set(base.sid) != set(caf.sid):
        raise ValueError("B3 and CAF@B3 test cohorts differ")
    merged = base.merge(caf, on="sid", suffixes=("_base", "_caf"), validate="one_to_one")
    for column in ("ticker", "T", "y"):
        if not (merged[f"{column}_base"] == merged[f"{column}_caf"]).all():
            raise ValueError(f"Paired sample {column} differs")
    return merged


def majority_vote(paths: list[Path]) -> pd.DataFrame:
    if len(paths) != 3:
        raise ValueError("Scheme uses exactly 3 seeds")
    frames = [pd.read_csv(p, dtype={"sid": str, "ticker": str, "T": str}) for p in paths]
    first = frames[0].sort_values("sid").reset_index(drop=True)
    votes = [first.prediction.to_numpy(int)]
    for frame in frames[1:]:
        align(first, frame)
        votes.append(frame.set_index("sid").loc[first.sid, "prediction"].to_numpy(int))
    first["prediction"] = (np.stack(votes).sum(0) >= 2).astype(int)
    return first


def compare(base: pd.DataFrame, caf: pd.DataFrame, seed: int = 2026) -> dict:
    merged = align(base, caf)
    y = merged.y_base.to_numpy(int)
    base_prediction = merged.prediction_base.to_numpy(int)
    caf_prediction = merged.prediction_caf.to_numpy(int)
    if len(y) == 0:
        raise ValueError("No paired samples")
    observed = float(matthews_corrcoef(y, caf_prediction) - matthews_corrcoef(y, base_prediction))
    rng = np.random.default_rng(seed)
    deltas = np.empty(1000)
    for i in range(1000):
        index = rng.integers(0, len(y), size=len(y))
        deltas[i] = matthews_corrcoef(y[index], caf_prediction[index]) - matthews_corrcoef(y[index], base_prediction[index])
    low, high = np.quantile(deltas, [0.025, 0.975])
    base_correct, caf_correct = base_prediction == y, caf_prediction == y
    b = int((base_correct & ~caf_correct).sum())
    c = int((~base_correct & caf_correct).sum())
    # One-sided centered-bootstrap test under H0: delta=0; +1 correction.
    p = float((1 + np.sum((deltas - observed) >= observed)) / 1001)
    return {"samples": len(y), "base_mcc": float(matthews_corrcoef(y, base_prediction)),
            "caf_mcc": float(matthews_corrcoef(y, caf_prediction)), "mcc_delta": observed,
            "bootstrap_ci95": [float(low), float(high)], "bootstrap_one_sided_p": p,
            "bootstrap_method": "paired IID sample bootstrap, percentile CI, centered-null one-sided p (+1 correction)",
            "resamples": 1000, "seed": seed, "mcnemar_exact_two_sided_p": float(binomtest(b, b+c).pvalue) if b+c else 1.0,
            "base_only_correct": b, "caf_only_correct": c,
            "limitation": "Scheme specifies IID sample resampling; cross-stock/date dependence is not adjusted"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", type=Path, required=True)
    parser.add_argument("--caf", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.baseline) != len(args.caf) or len(args.caf) not in (1, 3):
        raise SystemExit("Provide either one seed-0 CSV per model, or three CSVs per model for majority vote")
    if len(args.caf) == 3:
        base, caf = majority_vote(args.baseline), majority_vote(args.caf)
    else:
        base, caf = [pd.read_csv(paths[0], dtype={"sid": str, "ticker": str, "T": str}) for paths in (args.baseline, args.caf)]
    result = compare(base, caf)
    result["prediction_set"] = "three_seed_majority_vote" if len(args.caf) == 3 else "single_seed_expected_seed_0"
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
