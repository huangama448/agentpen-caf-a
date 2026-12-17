"""Check one finished CMIN run against the original split file and reported metrics."""

import argparse, csv, hashlib, json, math
from pathlib import Path
from collections import Counter
import numpy as np


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def check(root, folder):
    def load(name):
        return json.loads((folder / name).read_text())

    result = load("summary.json")
    ds = result["dataset"]
    assert ds in {"CMIN-US", "CMIN-CN"} and result["mode"] == "full"
    assert digest(root / "model.py") == result["model_sha256"]
    k = root / "inputs" / (ds + "_diagnostic_keys.csv")
    assert digest(k) == result["keys_sha256"]
    assert digest(root / "bundles" / (ds + ".npz")) == result["bundle_sha256"]
    assert digest(folder / "predictions.csv") == result["predictions_sha256"]
    assert digest(folder / "best.pt") == result["weights_sha256"]
    epochs = load("epochs.json")
    assert len(epochs) == result["epochs"]
    assert max(epochs, key=lambda e: e["dev"]["mcc"])["epoch"] == result["best_epoch"]
    assert epochs[result["best_epoch"] - 1]["dev"] == result["dev"]
    assert epochs[-1]["updates"] == math.ceil(result["split_sizes"][0] / 512) * result["epochs"]
    assert (
        result["epochs"] == result["max_epochs"]
        or result["epochs"] - result["best_epoch"] == result["patience"]
    )

    def records(path):
        with path.open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    original = records(k)
    pred = records(folder / "predictions.csv")
    key = lambda r: tuple(r[k] for k in ["dataset", "ticker", "T", "D", "split", "y"])
    assert Counter(map(key, pred)) == Counter(key(r) for r in original if r["split"] != "train")
    for s in ["dev", "test"]:
        part = [r for r in pred if r["split"] == s]
        assert all(
            float(r["p_up"]) >= 0
            and float(r["p_up"]) <= 1
            and int(r["prediction"]) == int(float(r["p_up"]) > 0.5)
            for r in part
        )
        n = len(part)
        c = Counter((int(r["y"]), int(r["prediction"])) for r in part)
        tn, fp, fn, tp = [c[i, j] for i in (0, 1) for j in (0, 1)]
        denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / denom if denom else 0.0
        acc = (tn + tp) / n
        assert abs(result[s]["acc"] - acc) < 1e-10 and abs(result[s]["mcc"] - mcc) < 1e-10
        assert int(result[s]["pred_up"]) == tp + fp
        print(
            ds,
            s,
            "n",
            n,
            "accuracy",
            round(acc, 5),
            "MCC",
            round(mcc, 5),
            "predicted up",
            tp + fp,
            "OK",
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="+", type=Path)
    for folder in ap.parse_args().folder:
        check(Path(__file__).resolve().parent, folder)
