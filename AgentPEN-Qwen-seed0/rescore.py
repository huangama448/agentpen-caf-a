"""Historical recalibration with expanding training blocks. Raw scores are immutable."""

from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
from candidates import digest, HERE, AP

DS = ["CMIN-US", "CMIN-CN", AP]
ARMS = ["raw", "history", "LEAKED_ORACLE"]
K = 10


def top(c, score):
    order = np.argsort(-score, axis=1, kind="stable")[:, :K]
    return np.take_along_axis(np.where(score >= 5, c, 0), order, axis=1)


def project(c, raw, vec, t, d, tr, train_y):
    # Only training labels are accepted here. Strictly earlier outcome days.
    assert len(train_y) == tr.sum()
    base = top(c, raw)
    means = np.zeros((len(c), 1024), np.float64)
    for j in range(K):
        means += vec[base[:, j]].astype(np.float64)
    means /= np.maximum(1, (base > 0).sum(1))[:, None]
    has = base[:, 0] != 0
    z = np.zeros_like(raw)
    direction = np.zeros(len(c), "i")
    fold = np.zeros(len(c), "i")
    log = []
    days = np.unique(t[tr])
    boundaries = list(np.array_split(days, 8))
    groups = [np.flatnonzero(tr & (t >= x[0]) & (t <= x[-1])) for x in boundaries]
    groups.append(np.flatnonzero(~tr))
    for i, te in enumerate(groups):
        fold[te] = i
        start = t[te].min()
        fit = (d[tr] < start) & has[tr]
        log.append(
            dict(
                block=i,
                applies_from=start,
                applies_to=t[te].max(),
                predicted=len(te),
                train_n=int(fit.sum()),
                max_train_D=d[tr][fit].max() if fit.any() else None,
            )
        )
        if not fit.any():
            continue
        assert d[tr][fit].max() < start
        x = means[tr][fit]
        y = train_y[fit] * 2.0 - 1.0
        center = x.mean(0)
        xc = x - center
        w = np.linalg.solve(xc.T @ xc + 0.25 * np.eye(1024), xc.T @ (y - y.mean()))
        # Standardize individual title projections using past raw top-10 slots.
        old = base[tr][fit]
        articles = np.unique(np.r_[old.ravel(), c[te].ravel()])
        vals = np.zeros(len(vec), np.float64)
        for j in range(0, len(articles), 4096):
            subset = articles[j : j + 4096]
            vals[subset] = vec[subset].astype("d") @ w - center @ w
        scale = max(1e-8, vals[old[old != 0]].std())
        vals[0] = 0
        z[te] = (vals[c[te]] / scale).astype("f")
        direction[te] = np.sign((means[te] - center) @ w).astype("i")
        direction[te[~has[te]]] = 0
    return z, direction, fold, log


def rerank(c, raw, z, side):
    # Keep original score for cold starts / no initial news.
    s = np.where(side[:, None] == 0, raw, 0.60 * raw + 2 * (1 + side[:, None] * np.tanh(z)))
    return np.where(c > 0, s, 0).astype("f")


def make(ds):
    src = HERE / "cache"
    path = src / f"{ds}_windows.npz"
    tab = src / f"{ds}_articles.parquet"
    emb = src / f"{ds}_gte.npy"
    key = HERE / "inputs" / f"{ds}_diagnostic_keys.csv"
    ids = pd.read_csv(key, keep_default_na=False)
    assert json.loads((HERE / "audit" / f"{ds}_source.json").read_text())["keys_sha"] == digest(key)
    news = pd.read_parquet(tab)
    vec = np.load(emb, mmap_mode="r")
    inp = dict(np.load(path))
    c = inp["candidates"]
    raw = inp["score"][c]
    assert vec.shape == (len(news) + 1, 1024) and not vec[0].any()
    assert np.array_equal(inp["score"][1:], news.relevance)
    y = ids.y.values
    split = ids.split.map({"train": 0, "dev": 1, "test": 2}).to_numpy("int8")
    tr = split == 0
    z, direction, fold, log = project(c, raw, vec, ids["T"].values, ids.D.values, tr, y[tr])
    scores = {"raw": raw, "history": rerank(c, raw, z, direction)}
    # Separate positive control. Deliberately invalid as a forecast.
    oracle_side = np.where(direction == 0, 0, y * 2 - 1)
    scores["LEAKED_ORACLE"] = rerank(c, raw, z, oracle_side)
    chosen = {a: top(c, scores[a]) for a in ARMS}
    s0 = chosen["raw"]
    assert np.array_equal(s0, np.where(raw[:, :10] >= 5, c[:, :10], 0))
    uu = np.unique(np.concatenate([x.ravel() for x in chosen.values()] + [np.array([0])]))
    out = HERE / "bundles"
    out.mkdir(exist_ok=True)
    # Deduplicate vector bytes for transport without rounding.
    vals = vec[uu]
    u, idx, inv = np.unique(vals.view("V2048").ravel(), return_index=True, return_inverse=True)
    assert idx[0] == 0
    v = vals[idx]
    assert np.array_equal(v[inv], vals)
    lut = np.zeros(len(vec), "i")
    lut[uu] = inv
    data = out / f"{ds}.npz"
    np.savez(
        data,
        price=inp["price"],
        valid=inp["valid"],
        split=split,
        y=y,
        vectors=v,
        **{a: lut[chosen[a]] for a in ARMS},
    )
    audit = HERE / "audit"
    i, j = np.nonzero(c)
    a = c[i, j]
    r = pd.DataFrame(
        {
            "sample": i,
            "slot": j,
            "ticker": ids.ticker.values[i],
            "T": ids["T"].values[i],
            "D": ids.D.values[i],
            "split": ids.split.values[i],
            "hid": news.hid.values[a - 1],
            "source": news.ticker.values[a - 1],
            "date": news.date.values[a - 1],
            "qwen": raw[i, j],
            "block": fold[i],
            "historical_direction": direction[i],
            "z": z[i, j],
            "recalibrated": scores["history"][i, j],
        }
    )
    assert (r.date <= r["T"]).all()
    for arm in ["raw", "history"]:
        r[arm + "_selected"] = (chosen[arm][i] == a[:, None]).any(1)
    r.to_parquet(audit / f"{ds}_scores.parquet", index=False, compression="zstd")
    danger = HERE / "LEAKED_ORACLE"
    danger.mkdir(exist_ok=True)
    pd.DataFrame(
        {
            "sample": i,
            "slot": j,
            "hid": r.hid,
            "label_used_for_reranking": oracle_side[i],
            "LEAKED_score": scores["LEAKED_ORACLE"][i, j],
            "selected": (chosen["LEAKED_ORACLE"][i] == a[:, None]).any(1),
        }
    ).to_parquet(danger / f"{ds}_LEAKED.parquet", index=False, compression="zstd")
    stats = {}
    for k, name in enumerate(["train", "dev", "test"]):
        b = split == k
        stats[name] = dict(
            n=int(b.sum()),
            used=int((b & (direction != 0)).sum()),
            ridge_correct=int((b & (direction == y * 2 - 1)).sum()),
            score_changes=int(((scores["history"] != raw) & b[:, None]).sum()),
            candidates=int((c[b] > 0).sum()),
        )
        for arm, x in chosen.items():
            changed = (np.sort(x, 1) != np.sort(s0, 1)).any(1)
            stats[name][arm] = dict(
                empty=int((x[b, 0] == 0).sum()),
                set_changed=int(changed[b].sum()),
                slots=int((x[b] > 0).sum()),
            )
    info = dict(
        dataset=ds,
        matched=len(ids),
        keys_sha256=digest(key),
        data_sha256=digest(data),
        candidate_hashes={x.name: digest(x) for x in (tab, emb, path)},
        blocks=log,
        stats=stats,
    )
    (out / f"{ds}.json").write_text(json.dumps(info, indent=2))
    print(ds, len(v), stats["test"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="*", default=DS)
    args = p.parse_args()
    for dataset in args.datasets:
        make(dataset)
