"""A-14: run C-supplied CAF on B3, two markets x three seeds, same frozen LR."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from data.build_dataset import write_json
from eval.train_a import load_caf_factory, run
from scripts.compare_generality_a import compare, majority_vote
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caf-factory", default="models.caf:build_model")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--baseline-index", type=Path, default=ROOT / "results/a_baseline_runs.json")
    args = parser.parse_args()
    load_caf_factory(args.caf_factory)  # fail before creating any experiment if C is not ready
    selected_file = ROOT / "configs/a_selected_lr.json"
    if not selected_file.exists():
        raise SystemExit("Complete US/seed-0 backbone LR search first")
    if not args.baseline_index.exists():
        raise SystemExit("B3 baseline run index is missing; complete A baselines first")
    baseline_runs = json.loads(args.baseline_index.read_text(encoding="utf-8"))
    selected_lr = json.loads(selected_file.read_text(encoding="utf-8"))["learning_rate"]
    baseline_lookup = {(r["market"], r["seed"]): Path(r["run"]) for r in baseline_runs if r["model"] == "B3"}
    for market in ("US", "CN"):
        for seed in (0, 1, 2):
            path = baseline_lookup.get((market, seed))
            if path is None or not (path / "test_predictions.csv").exists():
                raise SystemExit(f"Missing real B3 test predictions for {market} seed={seed}")
            baseline_meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
            baseline_config = baseline_meta["config"]
            if baseline_meta.get("smoke_only") or baseline_meta.get("validation_only"):
                raise SystemExit("Synthetic/tuning B3 results cannot be used for generality")
            if (baseline_config["model"] != "B3" or baseline_config["market"] != market or
                baseline_config["seed"] != seed or baseline_config["learning_rate"] != selected_lr or
                baseline_config.get("attention_implementation") != "shared_handwritten"):
                raise SystemExit("B3 run does not match the selected LR, market/seed or updated attention implementation")
    config = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    config.update({"learning_rate": selected_lr,
                   "model": "CAF@B3", "sample_file": "samples_b3.parquet", "device": args.device,
                   "caf_factory": args.caf_factory})
    runs = []
    for market in ("US", "CN"):
        for seed in (0, 1, 2):
            folder = run({**config, "market": market, "seed": seed})
            runs.append({"market": market, "seed": seed, "run": str(folder)})
            write_json(ROOT / "results/a_generality_runs.json", runs)
    comparisons = []
    caf_lookup = {(r["market"], r["seed"]): Path(r["run"]) for r in runs}
    for market in ("US", "CN"):
        baseline_paths = [baseline_lookup[(market, s)] / "test_predictions.csv" for s in (0, 1, 2)]
        caf_paths = [caf_lookup[(market, s)] / "test_predictions.csv" for s in (0, 1, 2)]
        for mode in ("seed0", "three_seed_majority_vote"):
            if mode == "seed0":
                base, caf = [pd.read_csv(paths[0], dtype={"sid": str, "ticker": str, "T": str}) for paths in (baseline_paths, caf_paths)]
            else:
                base, caf = majority_vote(baseline_paths), majority_vote(caf_paths)
            comparisons.append({"market": market, "prediction_set": mode, **compare(base, caf)})
    write_json(ROOT / "results/a_generality_comparisons.json", comparisons)


if __name__ == "__main__":
    main()
