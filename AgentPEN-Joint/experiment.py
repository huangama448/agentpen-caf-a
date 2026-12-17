"""Four pre-specified, matched arms. No target changes or return filters."""

from pathlib import Path
import numpy as np
import torch, json, csv, hashlib, argparse
from collections import defaultdict
from train import sha, HERE, Config, fit, test, write

DS = list(json.loads((HERE / "paper.json").read_text()))
ARMS = ["joint", "price", "text", "swapped"]


def getdata(ds):
    folder = HERE / "data"
    meta = json.loads((folder / f"{ds}.json").read_text())
    k = folder / f"{ds}_keys.csv"
    path = folder / f"{ds}.npz"
    assert sha(k) == meta["keys_sha256"] and sha(path) == meta["data_sha256"]
    with k.open() as f:
        rows = list(csv.DictReader(f))
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    assert meta["n"] == len(rows) == len(data["split"]) == len(data["y"])
    assert data["valid"].all() and data["lookup"].max() < len(data["vectors"])
    assert data["lookup"].min() >= 0 and not data["vectors"][0].any()
    assert data["lookup"].shape == (len(rows), 10) and data["price"].shape == (len(rows), 5, 3)
    assert np.isfinite(data["vectors"]).all() and np.isfinite(data["price"]).all()
    assert all(
        r["dataset"] == ds
        and r["T"] < r["D"]
        and int(r["y"]) == y
        and r["split"] == ["train", "dev", "test"][s]
        for r, y, s in zip(rows, data["y"], data["split"], strict=True)
    )
    return data, rows, meta


def rearrange(rows, lookup, seed=0):
    """Derange whole news bags within date and slot count, keeping singleton groups untouched."""
    pool = defaultdict(list)
    for j, (r, n) in enumerate(zip(rows, (lookup != 0).sum(1))):
        if n:
            pool[(r["split"], r["T"], int(n))].append(j)
    rng = np.random.default_rng(seed)
    ix = np.arange(len(rows))
    for g in pool.values():
        if len(g) < 2:
            continue
        h = rng.permutation(g)
        ix[h] = np.roll(h, 1)
    assert np.array_equal(np.sort(ix), np.arange(len(rows)))
    assert np.array_equal(lookup != 0, lookup[ix] != 0)
    assert all(
        rows[i]["T"] == rows[j]["T"]
        and rows[i]["split"] == rows[j]["split"]
        and (i == j or rows[i]["ticker"] != rows[j]["ticker"])
        for i, j in enumerate(ix)
    )
    return ix


def arm_data(arm, data, rows):
    d = data.copy()
    if arm == "price":
        d["lookup"] = np.zeros_like(data["lookup"])
    elif arm == "text":
        # Also removes history labels, which the model derives from the price input.
        d["price"] = np.zeros_like(data["price"])
    elif arm == "swapped":
        d["lookup"] = data["lookup"][rearrange(rows, data["lookup"])]
    else:
        assert arm == "joint"
    return d


def run(out, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for phase in ["fit", "test"]:
        for ds in DS:
            data, rows, meta = getdata(ds)
            for arm in ARMS:
                f = out / ds / arm
                d = arm_data(arm, data, rows)
                print(phase, ds, arm, flush=True)
                if phase == "fit":
                    # Equation 4 uses attention output. Masking all news uses the price-only fallback.
                    fit(ds, d, meta, f, 0, 12, Config(residual=False))
                    info = json.loads((f / "fit.json").read_text())
                    info.update(arm=arm, experiment_sha=sha(HERE / "experiment.py"))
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
                    result.update(arm=arm)
                    write(f / "result.json", result)
                del d
            del data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    run(args.out, args.threads)
