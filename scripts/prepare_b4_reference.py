# Codex 辅助编写，按 A 样本哈希和 B 来源清单核对普通 B4。人工复核见 README_C。
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.c_pipeline import read, sha, require, atomic_json, windows
from eval.metrics import predictions_metrics


def adapt(src, art, scope, m, s):
    manifest = read(src / "manifest.json")
    a = read(art / "manifest.json")
    meta = manifest["markets"][m]
    digest = sha(art / m / "samples.parquet")
    require(scope == a["scope"] == manifest["scope"] and a["version"] == manifest["version"], "version")
    require(
        meta["samples_sha256"] == digest == a["markets"][m]["sha256"]["samples.parquet"], "sample hash"
    )
    file = src / f"B4_{m}.json"
    require(sha(file) == meta["sha256"], "B4 hash")
    values = read(file)["B4_" + s]
    out = {k: values[k] for k in ("n", "acc", "mcc", "f1", "up_ratio")}
    x = windows(art / m, "samples.parquet", s == "test")
    x = x[x.split == s]
    require(
        out["n"] == len(x) == a["markets"][m]["counts"][s] == meta["counts"][s] and len(x) > 0, "count"
    )
    for k in ("acc", "mcc", "f1", "up_ratio"):
        require((-1 if k == "mcc" else 0) <= out[k] <= 1, "invalid " + k)
    pred = src / f"B4_{m}_{s}.csv"
    mode = "summary only"
    if pred.exists() or s in meta.get("predictions", {}):
        require(sha(pred) == meta["predictions"][s], "prediction hash")
        frame = (
            pd.read_csv(pred, dtype={"ticker": str, "T": str})
            .set_index("sid", verify_integrity=True)
            .sort_index()
        )
        require(frame.index.equals(x.index) and np.array_equal(frame.y, x.y), "B4 alignment")
        for col in ("ticker", "T"):
            if col in frame:
                require(np.array_equal(frame[col], x[col]), col)
        metrics = predictions_metrics(x.y, frame["prediction" if "prediction" in frame else "pred"])
        for k in ("acc", "mcc", "f1", "up_ratio"):
            v = metrics["predicted_up_ratio" if k == "up_ratio" else k]
            require(np.isclose(v, out[k], atol=5.1e-5, rtol=0), "B4 " + k)
            out[k] = v
        mode = "recomputed"
    return dict(
        out,
        market=m,
        split=s,
        scope=scope,
        version=a["version"],
        samples_sha256=digest,
        source_sha256=sha(file),
        manifest_sha256=sha(src / "manifest.json"),
        mode=mode,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=["subset", "full"], required=True)
    for k in ["input", "artifact-root", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    status = {}
    for m, s in [("US", "val"), ("CN", "val")] + ([("US", "test")] if a.scope == "full" else []):
        path = a.output / f"B4_{m}_{s}.json"
        try:
            row = adapt(a.input, a.artifact_root, a.scope, m, s)
            atomic_json(path, row)
            status[path.name] = sha(path)
        except (OSError, ValueError, TypeError, KeyError) as e:
            status[path.name] = "missing: " + str(e)
    atomic_json(a.output / "status.json", status)
    print(status)


if __name__ == "__main__":
    main()
