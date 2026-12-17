"""One seed, three datasets. All model choices lock before any test evaluation."""

from pathlib import Path
import argparse, csv, json, os
import numpy as np
import torch
from train import sha, fit, test, Config, write

HERE = Path(__file__).resolve().parent
DS = ["AgentPEN-US", "CMIN-US", "CMIN-CN"]
ARMS = ["raw", "history", "LEAKED_ORACLE"]


def folder(out, ds, arm):
    sub = "LEAKED_ORACLE" if arm == ARMS[-1] else "runs/" + arm
    return out / sub / ds / "seed_0"


def load(ds, arm):
    assert arm in ARMS and ds in DS
    key = HERE / "inputs" / f"{ds}_diagnostic_keys.csv"
    path = HERE / "bundles" / f"{ds}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    assert (
        meta["dataset"] == ds
        and sha(path) == meta["data_sha256"]
        and sha(key) == meta["keys_sha256"]
    )
    with key.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with np.load(path, allow_pickle=False) as data:
        d = {k: data[k] for k in ["price", "valid", "split", "y", "vectors"]}
        d["lookup"] = data[arm]
    assert len(rows) == meta["matched"] == len(d["y"]) == len(d["split"]) == len(d["price"])
    assert all(
        row["dataset"] == ds
        and row["T"] < row["D"]
        and int(row["y"]) == y
        and ["train", "dev", "test"][s] == row["split"]
        for row, s, y in zip(rows, d["split"], d["y"], strict=True)
    )
    assert d["lookup"].shape == (len(rows), 10) and d["valid"][:, -2:].all()
    assert d["lookup"].min() >= 0 and d["lookup"].max() < len(d["vectors"])
    assert not d["vectors"][0].any() and np.isfinite(d["vectors"]).all()
    assert np.isfinite(d["price"]).all()
    return d, rows, meta


def run(out, arms):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for phase in ["fit", "test"]:
        for arm in arms:
            for ds in DS:
                f = folder(out, ds, arm)
                d, rows, meta = load(ds, arm)
                print(phase, ds, arm, flush=True)
                if phase == "fit":
                    fit(ds, d, meta, f, 0, 12, Config())
                    info = json.loads((f / "fit.json").read_text())
                    info.update(
                        arm=arm,
                        uses_current_truth_for_retrieval=arm == ARMS[-1],
                        experiment_sha=sha(HERE / "experiment.py"),
                    )
                    write(f / "fit.json", info)
                else:
                    info = json.loads((f / "fit.json").read_text())
                    assert (
                        info["arm"] == arm
                        and info["data_sha"] == meta["data_sha256"]
                        and info["seed"] == 0
                    )
                    assert info["train_sha"] == sha(HERE / "train.py") and info[
                        "experiment_sha"
                    ] == sha(HERE / "experiment.py")
                    test(f, d, rows)
                    result = json.loads((f / "result.json").read_text())
                    assert result["pred_sha"] == sha(f / "predictions.csv") and info[
                        "weight_sha"
                    ] == sha(f / "best.pt")
                    result.update(arm=arm, uses_current_truth_for_retrieval=arm == ARMS[-1])
                    write(f / "result.json", result)
                del d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--include-leakage-diagnostic", action="store_true")
    args = p.parse_args()
    run(args.out, ARMS if args.include_leakage_diagnostic else ARMS[:2])
