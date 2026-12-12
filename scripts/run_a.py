"""Scheme A-10 to A-12: US seed-0 LR search, then 2 markets x 3 seeds.

Only validation selects LR. Uses C's unified training framework after handoff.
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
from eval.train import run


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
                         "sample_file": "samples.parquet", "learning_rate": learning_rate,
                         "experiment": f"A_tune_lr{learning_rate:g}"}
            folder = run(candidate, validation_only=True)
            result = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            candidates.append({"learning_rate": learning_rate,
                               "val_mcc": result["splits"]["val"]["mcc"],
                               "validation": result["splits"]["val"], "run": str(folder)})
        selected = max(candidates, key=lambda x: x["val_mcc"])
        validation = selected["validation"]
        checkpoint = {"acc_in_53_57_percent": 0.53 <= validation["acc"] <= 0.57,
                      "mcc_above_0_03": validation["mcc"] > 0.03,
                      "predicted_up_in_15_85_percent": 0.15 <= validation["predicted_up_ratio"] <= 0.85}
        checkpoint["passed"] = all(checkpoint.values())
        write_json(selected_file, {"learning_rate": selected["learning_rate"], "market": "US", "seed": 0,
                                   "metric": "val_mcc", "candidates": candidates,
                                   "validation": validation, "checkpoint2": checkpoint,
                                   "training_entry": "eval.train.run", "test_used_for_selection": False})
        if checkpoint["passed"]:
            shared = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
            shared["learning_rate"] = selected["learning_rate"]
            (ROOT / "configs/base.yaml").write_text(yaml.safe_dump(shared, allow_unicode=True, sort_keys=False), encoding="utf-8")
            for path in (ROOT / "configs/exp").glob("*.yaml"):
                try:
                    experiment = yaml.safe_load(path.read_text(encoding="utf-8"))
                except yaml.YAMLError:
                    continue
                if isinstance(experiment, dict) and "model" in experiment:
                    experiment["learning_rate"] = selected["learning_rate"]
                    path.write_text(yaml.safe_dump(experiment, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(json.dumps({"selected_lr": selected["learning_rate"], "validation": validation, "checkpoint2": checkpoint}), flush=True)
    if args.mode in {"baselines", "all"}:
        if not selected_file.exists():
            raise SystemExit("Run --mode tune first. Shared LR must be selected on US validation only.")
        selection = json.loads(selected_file.read_text(encoding="utf-8"))
        if not selection.get("checkpoint2", {}).get("passed"):
            raise SystemExit("Checkpoint 2 failed. Diagnose the backbone before launching the baseline grid; see configs/a_selected_lr.json.")
        config["learning_rate"] = selection["learning_rate"]
        index_path = ROOT / "results/a_baseline_runs.json"
        runs = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else []
        completed = {(r["market"], r["model"], r["seed"]): r for r in runs}
        for market in ("US", "CN"):
            for model in args.models:
                for seed in (0, 1, 2):
                    previous = completed.get((market, model, seed))
                    if previous is not None:
                        folder = Path(previous["run"])
                        if not (folder / "test_predictions.csv").exists() or not (folder / "metrics.json").exists():
                            raise SystemExit(f"Incomplete indexed run; inspect {folder}")
                        continue
                    experiment = {**config, "market": market, "model": model, "seed": seed,
                                  "experiment": f"A_{model}",
                                  "sample_file": {"B3": "samples_b3.parquet", "B5": "samples_b5.parquet"}.get(model, "samples.parquet")}
                    folder = run(experiment)
                    runs.append({"market": market, "model": model, "seed": seed, "run": str(folder)})
                    write_json(index_path, runs)


if __name__ == "__main__":
    main()
