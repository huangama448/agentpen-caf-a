"""Scheme A-10 to A-12: US seed-0 LR search, then 2 markets x 3 seeds.

Only validation selects LR. Frozen LR is recorded separately for C to merge.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from data.build_dataset import write_json
from eval.train_a import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["tune", "baselines", "all"], default="all")
    parser.add_argument("--models", nargs="+", choices=["B0", "B1", "B2", "B3", "B5"], default=["B0", "B1", "B2", "B3", "B5"])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    config["device"] = args.device
    selected_file = ROOT / "configs/a_selected_lr.json"
    if args.mode in {"tune", "all"}:
        if selected_file.exists():
            raise SystemExit("LR is already frozen; do not silently retune after seeing test results. Review existing selection.")
        candidates = []
        for learning_rate in (1e-4, 3e-4):
            candidate = {**config, "model": "B2", "market": "US", "seed": 0,
                         "sample_file": "samples.parquet", "learning_rate": learning_rate}
            folder = run(candidate, validation_only=True)
            result = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            candidates.append({"learning_rate": learning_rate,
                               "val_mcc": result["splits"]["val"]["mcc"], "run": str(folder)})
        selected = max(candidates, key=lambda x: x["val_mcc"])
        write_json(selected_file, {"learning_rate": selected["learning_rate"], "market": "US", "seed": 0,
                                   "metric": "val_mcc", "candidates": candidates,
                                   "test_used_for_selection": False})
    if args.mode in {"baselines", "all"}:
        if not selected_file.exists():
            raise SystemExit("Run --mode tune first. Shared LR must be selected on US validation only.")
        config["learning_rate"] = json.loads(selected_file.read_text(encoding="utf-8"))["learning_rate"]
        runs = []
        for market in ("US", "CN"):
            for model in args.models:
                for seed in (0, 1, 2):
                    experiment = {**config, "market": market, "model": model, "seed": seed,
                                  "sample_file": {"B3": "samples_b3.parquet", "B5": "samples_b5.parquet"}.get(model, "samples.parquet")}
                    folder = run(experiment)
                    runs.append({"market": market, "model": model, "seed": seed, "run": str(folder)})
                    write_json(ROOT / "results/a_baseline_runs.json", runs)


if __name__ == "__main__":
    main()
