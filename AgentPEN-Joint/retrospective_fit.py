"""Repeat matched training on aggregate-fitted diagnostics. Never report as blind testing."""

from experiment import DS, ARMS, arm_data
from train import HERE, fit, test, Config, sha, write
import argparse, json, torch, numpy as np, csv
from pathlib import Path


def retrospective(ds):
    base = HERE / "retrospective"
    meta = json.loads((base / f"{ds}.json").read_text())
    assert meta["uses_published_test_statistics"] and meta["dataset"] == ds
    k = base / f"{ds}_keys.csv"
    p = base / f"{ds}.npz"
    assert sha(k) == meta["keys_sha256"] and sha(p) == meta["data_sha256"]
    with np.load(p, allow_pickle=False) as inp:
        data = dict(inp)
    with k.open() as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows) == meta["n"]
        and np.isfinite(data["vectors"]).all()
        and np.isfinite(data["price"]).all()
    )
    assert np.array_equal(data["y"], np.array([int(x["y"]) for x in rows]))
    assert all(
        x["T"] < x["D"] and x["split"] == ["train", "dev", "test"][s]
        for x, s in zip(rows, data["split"], strict=True)
    )
    return data, rows, meta


def run(out, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for part in ["fit", "test"]:
        for ds in DS:
            data, rows, meta = retrospective(ds)
            for arm in ARMS:
                d = arm_data(arm, data, rows)
                loc = out / ds / arm
                print(part, ds, arm, flush=True)
                if part == "fit":
                    fit(ds, d, meta, loc, 0, 12, Config(residual=False))
                    entry = json.loads((loc / "fit.json").read_text())
                    entry.update(
                        arm=arm,
                        uses_published_test_statistics=True,
                        experiment_sha=sha(HERE / "experiment.py"),
                        driver_sha=sha(Path(__file__)),
                    )
                    write(loc / "fit.json", entry)
                else:
                    entry = json.loads((loc / "fit.json").read_text())
                    assert (
                        entry["arm"] == arm
                        and entry["data_sha"] == meta["data_sha256"]
                        and entry["driver_sha"] == sha(Path(__file__))
                    )
                    test(loc, d, rows)
                    result = json.loads((loc / "result.json").read_text())
                    result.update(arm=arm, uses_published_test_statistics=True)
                    write(loc / "result.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    run(a.out, a.threads)
