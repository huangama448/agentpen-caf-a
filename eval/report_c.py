"""C-9 result aggregation. Exclude synthetic/validation-only runs by default."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd


def collect(root):
    rows = []
    for path in sorted(Path(root).glob("*/metrics.json")):
        meta_path = path.parent / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("synthetic_only", meta.get("smoke_only", False)) or meta.get("validation_only", False):
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        test = metrics.get("splits", {}).get("test")
        if test is None:
            continue
        config = meta["config"]
        rows.append({"market": config["market"], "experiment": config.get("experiment", config["model"]),
                     "seed": config["seed"], **{k: test[k] for k in ("acc", "mcc", "f1", "predicted_up_ratio")},
                     "parameters": meta.get("parameter_count"), "caf_parameters": meta.get("caf_parameter_count", 0),
                     "epoch_seconds": meta.get("epoch_seconds_mean"), "peak_cuda_bytes": meta.get("peak_cuda_memory_bytes"),
                     "run": str(path.parent), "commit": meta.get("git", {}).get("commit")})
    frame = pd.DataFrame(rows)
    if len(frame) and frame.duplicated(["market", "experiment", "seed"]).any():
        raise ValueError("Multiple runs for the same market/experiment/seed; choose explicit run directories")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/tables"))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    frame = collect(args.results)
    if frame.empty:
        parser.exit(0, "No verified formal test results; no result table was fabricated.\n")
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output / "runs.csv", index=False)
    grouped = frame.groupby(["market", "experiment"])
    summary = grouped[["acc", "mcc", "f1"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary["seeds"] = grouped.seed.nunique()
    summary["complete_three_seeds"] = grouped.seed.apply(lambda s: set(s) == {0, 1, 2})
    summary.to_csv(args.output / "main_results.csv")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for market, part in summary.reset_index().groupby("market"):
            complete = part[part.complete_three_seeds]
            if complete.empty:
                continue
            fig, ax = plt.subplots(figsize=(max(6, len(complete) * .5), 4))
            ax.bar(complete.experiment, complete.mcc_mean, yerr=complete.mcc_std, capsize=3)
            ax.set_ylabel("Test MCC (mean +/- sample SD, 3 seeds)")
            ax.tick_params(axis="x", rotation=45)
            fig.tight_layout()
            fig.savefig(args.output / f"mcc_{market}.png", dpi=180)
            plt.close(fig)


if __name__ == "__main__":
    main()
