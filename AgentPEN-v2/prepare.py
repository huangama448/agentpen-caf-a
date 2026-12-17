"""Rebuild two CMIN input tables from the fixed diagnostic keys, price quotes and frozen GTE."""

from pathlib import Path
import argparse, hashlib, json, gc
import numpy as np
import pandas as pd
from source_data.data import read_news, NewsMemory
from source_data.features import fingerprint

HERE = Path(__file__).resolve().parent


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(m, root):
    ds = "CMIN-" + m
    key = HERE / "inputs" / f"{ds}_diagnostic_keys.csv"
    ids = pd.read_csv(key, keep_default_na=False)
    rule = json.loads((HERE / "inputs/rules.json").read_text())[ds]
    assert not ids.duplicated(["ticker", "D"]).any() and ids.dataset.eq(ds).all()
    p = pd.read_parquet(root / "prices.parquet").sort_values(["ticker", "date"])
    assert not p.duplicated(["ticker", "date"]).any()
    ti = pd.MultiIndex.from_frame(p[["ticker", "date"]])
    t = ti.get_indexer(pd.MultiIndex.from_arrays([ids.ticker, ids["T"]]))
    nxt = ti.get_indexer(pd.MultiIndex.from_arrays([ids.ticker, ids.D]))
    assert np.all(t >= 0) and np.array_equal(t + 1, nxt)
    col = p[["adjclose", "high", "low"]].to_numpy(dtype=float, copy=True)
    ret = col[nxt, 0] / col[t, 0] - 1
    assert np.array_equal((ret > 0), ids.y)
    assert np.all((ret >= rule["up_inclusive"] - 1e-12) | (ret <= rule["down_inclusive"] + 1e-12))
    col[:, 1:] *= (p.adjclose / p.close).to_numpy()[:, None]
    win = t[:, None] + np.arange(-4, 1)
    sym = p.ticker.to_numpy()
    valid = (
        (win > 0)
        & (sym[win] == ids.ticker.to_numpy()[:, None])
        & (sym[win - 1] == ids.ticker.to_numpy()[:, None])
    )
    price = np.zeros((len(t), 5, 3), "f")
    i = win[valid]
    price[valid] = col[i] / col[i - 1, :1] - 1
    x = price[valid]
    assert (
        np.isfinite(x).all()
        and np.all(x[:, 0] <= x[:, 1] + 1e-6)
        and np.all(x[:, 0] >= x[:, 2] - 1e-6)
    )
    split = ids.split.map({"train": 0, "dev": 1, "test": 2}).to_numpy("int8")
    for part, (a, b) in rule["intervals"].items():
        day = ids[rule["split_by"]]
        assert np.array_equal((day >= a) & (day < b), ids.split == part)
    print(ds, "prices valid", len(t), flush=True)
    news = read_news(root)
    mem = NewsMemory(news, ids.ticker.unique(), threshold=5)
    day = ids["T"].to_numpy().astype("datetime64[D]").astype(int)
    start = p.date.to_numpy()[np.maximum(win[:, 0], 0)].astype("datetime64[D]").astype(int)
    rows = np.zeros((len(t), 10), "i")
    cross = older = 0
    for ticker, g in ids.groupby("ticker"):
        order = g.sort_values("T").index
        for r, chosen in zip(
            order, mem.windows(ticker, ((day[j], None) for j in order), 10), strict=True
        ):
            for j in chosen:
                assert mem.days[j] <= day[r] <= mem.expires[j]
                cross += int(mem.sources[j] != ticker)
                older += int(mem.days[j] < start[r])
            rows[r, : len(chosen)] = np.array(chosen, dtype="i") + 1
    hids = news.hid.to_numpy()
    selected = np.unique(rows[rows != 0])
    folder = HERE / "bundles"
    folder.mkdir(exist_ok=True)
    pd.DataFrame(np.concatenate([[""], hids])[rows], columns=[f"h{i}" for i in range(10)]).to_csv(
        folder / f"{ds}_selected.csv.gz", index=False
    )
    del mem
    gc.collect()
    print(ds, "selected", len(selected), flush=True)
    emb = root / "emb"
    meta = json.loads((emb / "gte_meta.json").read_text())["identity"]
    idx = json.loads((emb / "hid_index.json").read_text())
    mapping = np.array([idx[h] for h in hids])
    assert np.array_equal(np.sort(mapping), np.arange(len(hids)))
    assert fingerprint(news.iloc[np.argsort(mapping)]) == meta["headline_hid_text_sha256"]
    full = np.load(emb / "gte.npy", mmap_mode="r")
    vec = np.zeros((len(selected) + 1, 1024), "float16")
    vec[1:] = full[mapping[selected - 1]]
    assert np.isfinite(vec).all() and np.allclose(
        np.linalg.norm(vec[1:].astype("f"), axis=1), 1, atol=0.003
    )
    lookup = np.searchsorted(np.r_[0, selected], rows).astype("i")
    data = folder / f"{ds}.npz"
    np.savez(
        data,
        price=price,
        valid=valid,
        lookup=lookup,
        vectors=vec,
        y=ids.y.to_numpy("int64"),
        split=split,
    )
    manifest = dict(
        dataset=ds,
        matched=len(t),
        split_counts=np.bincount(split).tolist(),
        short=int((~valid).any(1).sum()),
        cutoff="T inclusive, daily",
        after_t=0,
        earlier_than_window=older,
        total_slots=int((rows > 0).sum()),
        cross_source=cross,
        empty=int((rows[:, 0] == 0).sum()),
        selected_unique=len(selected),
        source_gte=meta,
        price_source=sha(root / "prices.parquet"),
        annotations=sha(root / "relevance.parquet"),
        keys_sha256=sha(key),
        data_sha256=sha(data),
    )
    (folder / f"{ds}.json").write_text(json.dumps(manifest, indent=2))
    print(ds, "saved", manifest["split_counts"], older, cross, manifest["empty"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts", type=Path)
    args = ap.parse_args()
    for m in ["US", "CN"]:
        build(m, args.artifacts / m)
