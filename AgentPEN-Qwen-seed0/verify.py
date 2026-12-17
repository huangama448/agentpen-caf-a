"""Verify all trained models locally without fitting or altering a checkpoint."""

import argparse, json, csv, math
from pathlib import Path
import numpy as np
import torch
from train import HERE, restore, ranking, sha, write
from experiment import ARMS, DS, folder, load


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def identity(x):
    return x["dataset"], x["ticker"], x["T"], x["D"], x["split"], int(x["y"])


def recount(data):
    from collections import Counter

    c = Counter((int(r["y"]), int(r["prediction"])) for r in data)
    a, b, c1, d = [c[k] for k in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    den = math.sqrt((a + b) * (a + c1) * (d + b) * (d + c1))
    p = np.array([float(r["p_up"]) for r in data])
    y = np.array([int(r["y"]) for r in data])
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    assert all(int(r["prediction"]) == int(float(r["p_up"]) > 0.5) for r in data)
    diff = p[y == 1, None] - p[y == 0]
    return dict(
        n=len(data),
        acc=(a + d) / len(data),
        mcc=(a * d - b * c1) / den if den else 0.0,
        auc=float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size),
        called_up=d + b,
        up=d + c1,
        tn=a,
        fp=b,
        fn=c1,
        tp=d,
    )


@torch.no_grad()
def verify_one(folder, ds, seed, d, keys, meta, replay=True):
    loc = folder / ds / f"seed_{seed}"
    fit = json.loads((loc / "fit.json").read_text())
    result = json.loads((loc / "result.json").read_text())
    log = json.loads((loc / "epochs.json").read_text())
    assert fit["dataset"] == ds and fit["seed"] == seed
    assert fit["data_sha"] == meta["data_sha256"] and fit["keys_sha"] == meta["keys_sha256"]
    assert fit["train_sha"] == sha(HERE / "train.py") and fit["model_sha"] == sha(HERE / "model.py")
    assert len(log) == fit["epochs"] and fit["best"] == max(log, key=ranking)
    assert fit["best"]["dev"] == result["dev"]
    for i, e in enumerate(log, 1):
        assert e["epoch"] == i and e["steps"] == i * math.ceil(
            meta["stats"]["train"]["n"] / fit["batch"]
        )
        assert abs(e["beta"] - min(1.0, (e["steps"] - 1) * 0.005)) < 1e-9
    assert result["pred_sha"] == sha(loc / "predictions.csv")
    rows = table(loc / "predictions.csv")
    assert sorted(map(identity, rows)) == sorted(identity(r) for r in keys if r["split"] != "train")
    saved = {identity(r): float(r["p_up"]) for r in rows}
    assert len(rows) == len(saved)
    for s in ("dev", "test"):
        part = [r for r in rows if r["split"] == s]
        for n, v in recount(part).items():
            assert abs(v - result[s][n]) < 1e-9, (ds, seed, s, n, v, result[s][n])
    info = dict(
        dataset=ds,
        seed=seed,
        n=len(rows),
        selection=fit["best"]["epoch"],
        eligible=fit["eligible"],
        metrics_checked=True,
    )
    if not replay:
        return info
    model, _ = restore(loc)
    raw = d["price"][(d["split"] == 0)[:, None] & d["valid"]].astype("float64")
    assert np.allclose(raw.mean(0), model.fusion.center.numpy(), rtol=1e-5, atol=1e-7)
    assert np.allclose(raw.std(0), model.fusion.scale.numpy(), rtol=1e-5, atol=1e-7)
    ordered = np.flatnonzero(d["split"] != 0)
    ref = np.array([saved[identity(keys[i])] for i in ordered])
    pred = []
    for i in range(0, len(ordered), 137):
        j = ordered[i : i + 137]
        lut = d["lookup"][j]
        x = torch.from_numpy(d["price"][j])
        news = torch.from_numpy(d["vectors"][lut]).float()
        mask = torch.from_numpy(lut != 0)
        valid = torch.from_numpy(d["valid"][j])
        res = model(x, news, mask, valid=valid, sample=False)
        pred.extend(torch.softmax(res["logits"], dim=1)[:, 1].tolist())
    calc = np.asarray(pred)
    info.update(
        max_error=float(np.max(abs(ref - calc))),
        changed=int(np.sum((calc > 0.5) != (ref > 0.5))),
        weight_sha=fit["weight_sha"],
    )
    assert info["max_error"] < 1e-5 and info["changed"] == 0, info
    return info


def validate(out):
    torch.set_num_threads(3)
    checks = []
    for ds in DS:
        for arm in ARMS:
            d, rows, meta = load(ds, arm)
            loc = folder(out, ds, arm)
            fit = json.loads((loc / "fit.json").read_text())
            result = json.loads((loc / "result.json").read_text())
            assert fit["experiment_sha"] == sha(HERE / "experiment.py")
            assert fit["arm"] == result["arm"] == arm
            assert (
                fit["uses_current_truth_for_retrieval"]
                == result["uses_current_truth_for_retrieval"]
                == (arm == ARMS[-1])
            )
            assert fit["epochs"] == 12 and fit["seed"] == 0
            check = verify_one(loc.parent.parent, ds, 0, d, rows, meta)
            check.update(arm=arm)
            checks.append(check)
            print(ds, arm, check["n"], check["changed"], check["max_error"], flush=True)
            del d
    write(out / "replay.json", checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    validate(p.parse_args().out)
