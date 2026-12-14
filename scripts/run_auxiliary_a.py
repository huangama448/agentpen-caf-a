"""Checkpoint-2 diagnosis and the pre-specified section-14 auxiliary fallback.

Run only after the two original US/seed0 LR candidates failed. No test evaluation.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from data.build_dataset import write_json
from eval.train import run


def main():
    initial_file = ROOT / "configs/a_selected_lr.json"
    initial = json.loads(initial_file.read_text(encoding="utf-8"))
    if initial["checkpoint2"]["passed"]:
        raise SystemExit("Initial backbone passed: the fallback is unnecessary")
    result_file = ROOT / "configs/a_auxiliary_lr.json"
    if result_file.exists():
        raise SystemExit("Auxiliary search already recorded; do not silently repeat")
    config = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    config.update(market="US", seed=0, device="cuda", sample_file="samples.parquet")
    progress_file = ROOT / "results/a_auxiliary_progress.json"
    progress = json.loads(progress_file.read_text(encoding="utf-8")) if progress_file.exists() else {"candidates": []}
    if "price_only_diagnostic" not in progress:
        folder = run({**config, "model": "B1", "learning_rate": initial["learning_rate"],
                      "experiment": "A_diagnostic_price_only"}, validation_only=True)
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        progress["price_only_diagnostic"] = {"run": str(folder), "validation": metrics["splits"]["val"]}
        write_json(progress_file, progress)
    for lr in (1e-4, 3e-4):
        if any(c["learning_rate"] == lr for c in progress["candidates"]):
            continue
        folder = run({**config, "model": "B2", "learning_rate": lr, "auxiliary_daily_direction_weight": .5,
                      "experiment": f"A_aux_tune_lr{lr:g}"}, validation_only=True)
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        progress["candidates"].append({"learning_rate": lr, "run": str(folder), "validation": metrics["splits"]["val"]})
        write_json(progress_file, progress)
    selected = max(progress["candidates"], key=lambda c: c["validation"]["mcc"])
    v = selected["validation"]
    checks = {"acc_in_53_57_percent": .53 <= v["acc"] <= .57, "mcc_above_0_03": v["mcc"] > .03,
              "predicted_up_in_15_85_percent": .15 <= v["predicted_up_ratio"] <= .85}
    checks["passed"] = all(checks.values())
    summary = {"protocol": "plan section 14, observed-daily-direction auxiliary CE, fixed weight 0.5",
               "auxiliary_daily_direction_weight": .5, "market": "US", "seed": 0, "metric": "val_mcc",
               "learning_rate": selected["learning_rate"], "validation": v, "checkpoint2": checks,
               "candidates": [{**c, "val_mcc": c["validation"]["mcc"]} for c in progress["candidates"]],
               "price_only_diagnostic": progress["price_only_diagnostic"], "test_used_for_selection": False,
               "training_entry": "eval.train.run", "initial_search_failed": True}
    write_json(result_file, summary)
    if checks["passed"]:
        write_json(ROOT / "configs/a_selected_lr_initial.json", initial)
        write_json(initial_file, summary)
        for path in [ROOT / "configs/base.yaml", *list((ROOT / "configs/exp").glob("*.yaml"))]:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and "model" in cfg:
                cfg.update(learning_rate=selected["learning_rate"], auxiliary_daily_direction_weight=.5)
                path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
