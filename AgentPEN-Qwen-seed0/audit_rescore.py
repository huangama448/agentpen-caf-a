"""Independently check the exported scores and verify invariance to withheld labels."""

import json
import numpy as np
import pandas as pd
from rescore import DS, ARMS, project, rerank, top, HERE, digest


def check(ds):
    data = dict(np.load(HERE / "bundles" / f"{ds}.npz"))
    meta = json.loads((HERE / "bundles" / f"{ds}.json").read_text())
    assert all(digest(HERE / "cache" / f) == h for f, h in meta["candidate_hashes"].items())
    ids = pd.read_csv(HERE / "inputs" / f"{ds}_diagnostic_keys.csv", keep_default_na=False)
    assert np.array_equal(ids.y, data["y"])
    table = pd.read_parquet(HERE / "cache" / f"{ds}_articles.parquet")
    with np.load(HERE / "cache" / f"{ds}_windows.npz") as archive:
        c = archive["candidates"]
        raw = archive["score"][c]
    v = np.load(HERE / "cache" / f"{ds}_gte.npy", mmap_mode="r")
    tr = ids.split.values == "train"
    y = ids.y.values.copy()
    y[~tr] = 1 - y[~tr]
    z, side, fold, blocks = project(c, raw, v, ids["T"].values, ids.D.values, tr, y[tr])
    test_scores = rerank(c, raw, z, side)
    df = pd.read_parquet(HERE / "audit" / f"{ds}_scores.parquet")
    i, j = np.nonzero(c)
    assert np.array_equal(i, df["sample"]) and np.array_equal(j, df.slot)
    assert np.array_equal(df.hid.values, table.hid.values[c[i, j] - 1])
    assert np.array_equal(df.qwen, raw[i, j]) and np.allclose(
        df.recalibrated, test_scores[i, j], atol=2e-6
    )
    assert (df.date <= df["T"]).all() and (df["T"] < df.D).all() and np.isfinite(test_scores).all()
    assert (0 <= test_scores).all() and (test_scores <= 10).all()
    assert blocks == meta["blocks"]
    assert all(r["max_train_D"] is None or r["max_train_D"] < r["applies_from"] for r in blocks)
    flips = rerank(c, raw, z, np.where(side == 0, 0, y * 2 - 1))
    leaked = rerank(c, raw, z, np.where(side == 0, 0, ids.y.values * 2 - 1))
    ctrl = pd.read_parquet(HERE / "LEAKED_ORACLE" / f"{ds}_LEAKED.parquet")
    assert np.allclose(ctrl.LEAKED_score, leaked[i, j], atol=2e-6)
    for a, s in zip(ARMS, [raw, test_scores, leaked], strict=True):
        selected = top(c, s)
        for start in range(0, len(c), 256):
            r = slice(start, start + 256)
            assert np.array_equal(data["vectors"][data[a][r]], v[selected[r]])
    nctrl = int(
        ((np.sort(top(c, leaked), axis=1) != np.sort(top(c, flips), axis=1)).any(1) & ~tr).sum()
    )
    assert nctrl > 0
    verified = dict(
        dataset=ds,
        scored=len(df),
        flipped_labels=int((~tr).sum()),
        original_order=True,
        raw_and_history_vectors_match=True,
        history_max_error=float(np.abs(df.recalibrated.values - test_scores[i, j]).max()),
        leaked_sets_changed_under_label_flip=nctrl,
    )
    print(verified, flush=True)
    return verified


if __name__ == "__main__":
    items = [check(ds) for ds in DS]
    (HERE / "audit" / "label_flip_check.json").write_text(json.dumps(items, indent=2))
