"""C-12: strict SID-paired comparisons, for seed 0 or three-seed voting."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from eval.metrics import compare_predictions, majority_vote


def load(path, allow_synthetic=False):
    path = Path(path)
    meta = path.parent / "meta.json"
    if not allow_synthetic:
        if not meta.exists():
            raise ValueError(f"Missing run provenance: {meta}")
        record = json.loads(meta.read_text(encoding="utf-8"))
        if record.get("synthetic_only", record.get("smoke_only", False)):
            raise ValueError("Synthetic runs cannot be compared as formal results")
        if path.name != "test_predictions.csv":
            raise ValueError("Formal significance uses fixed test predictions")
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()
    if len(args.baseline) != len(args.candidate) or len(args.baseline) not in (1, 3):
        parser.error("Supply one matched seed or three runs per model")
    base = [load(p, args.allow_synthetic) for p in args.baseline]
    candidate = [load(p, args.allow_synthetic) for p in args.candidate]
    a = base[0] if len(base) == 1 else majority_vote(base)
    b = candidate[0] if len(candidate) == 1 else majority_vote(candidate)
    report = compare_predictions(a, b, args.bootstrap, args.seed)
    report.update(synthetic_only=args.allow_synthetic, aggregation="single_seed" if len(base) == 1 else "majority_vote",
                  baseline_files=list(map(str, args.baseline)), candidate_files=list(map(str, args.candidate)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
