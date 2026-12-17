"""Cross-check prices, labels, news availability and embeddings against the released source files."""

import re, zipfile, json, os, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
HERE = SRC / "diagnostics"
HERE.mkdir(exist_ok=True)
RAW = Path(os.environ.get("ARTIFACTS", SRC.parents[1] / "work" / "artifacts"))


def load(m):
    ds = "CMIN-" + m
    keys = pd.read_csv(SRC / "inputs" / f"{ds}_diagnostic_keys.csv", dtype={"ticker": str})
    with np.load(SRC / "bundles" / f"{ds}.npz") as data:
        return keys, dict(data)


def check_price(m):
    ds = "CMIN-" + m
    k, z = load(m)
    p = (
        pd.read_parquet(RAW / m / "prices.parquet")
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    rule = json.loads((SRC / "inputs" / "rules.json").read_text())[ds]
    assert not k.duplicated(["ticker", "D"]).any()
    assert not k.duplicated(["ticker", "T"]).any()
    assert not p.duplicated(["ticker", "date"]).any()
    key = pd.MultiIndex.from_frame(p[["ticker", "date"]])
    t = key.get_indexer(pd.MultiIndex.from_arrays([k.ticker, k["T"]]))
    d = key.get_indexer(pd.MultiIndex.from_arrays([k.ticker, k["D"]]))
    assert t.min() >= 0 and (d == t + 1).all()
    r = p.adjclose.to_numpy()[d] / p.adjclose.to_numpy()[t] - 1
    assert np.array_equal(k.y, r > 0) and np.array_equal(k.y, z["y"])
    assert np.all((r >= rule["up_inclusive"] - 1e-12) | (r <= rule["down_inclusive"] + 1e-12))
    for i, s in enumerate(["train", "dev", "test"]):
        a, b = rule["intervals"][s]
        assert np.array_equal(
            (k[rule["split_by"]] >= a) & (k[rule["split_by"]] < b), k.split == s
        )
        assert np.array_equal(k.split == s, z["split"] == i)
    win = t[:, None] + np.arange(-4, 1)
    tick = p.ticker.to_numpy()
    valid = (
        (win > 0)
        & (tick[win] == k.ticker.to_numpy()[:, None])
        & (tick[win - 1] == k.ticker.to_numpy()[:, None])
    )
    assert np.all(win[valid] <= np.broadcast_to(t[:, None], win.shape)[valid])
    cols = p[["adjclose", "high", "low"]].to_numpy()
    previous = p.groupby("ticker").adjclose.shift(1).to_numpy()
    before = np.zeros_like(z["price"])
    after = np.zeros_like(before)
    i = win[valid]
    before[valid] = cols[i] / previous[i, None] - 1
    assert np.array_equal(valid, z["valid"])
    cols[:, 1:] *= (p.adjclose / p.close).to_numpy()[:, None]
    after[valid] = cols[i] / previous[i, None] - 1
    assert np.isfinite(after).all() and np.array_equal(before[:, :, 0], after[:, :, 0])

    def outside(a):
        close, high, low = a[valid].T
        return int(np.count_nonzero((close < low - 1e-6) | (close > high + 1e-6)))

    assert np.array_equal(after, z["price"]) and outside(after) == 0
    out = dict(
        samples=len(k),
        labels_checked=len(k),
        occurrences=int(valid.sum()),
        n_padded=int((~valid).any(1).sum()),
        bad_original=outside(before),
        bad_adjusted=outside(after),
        adjusted_hash=hashlib.sha256(after.tobytes()).hexdigest(),
    )
    cache = os.getenv("RAW_CACHE")
    if cache:
        q = pd.read_parquet(Path(cache) / (ds + "_raw_price.parquet"))
        idx = pd.MultiIndex.from_frame(q[["ticker", "date"]])
        loc = idx.get_indexer(pd.MultiIndex.from_arrays([k.ticker, k.D]))
        assert loc.min() >= 0 and np.allclose(q.r.to_numpy()[loc], r, rtol=1e-7, atol=1e-9)
        out["independent_returns"] = len(k)
    print(m, out, flush=True)
    (HERE / f"{m}_price.json").write_text(json.dumps(out, indent=2))


def check_news(m):
    ds = "CMIN-" + m
    root = RAW / m
    k, z = load(m)
    original = os.getenv("KEYS_ZIP")
    f = ds + "_diagnostic_keys.csv"
    if original:
        with zipfile.ZipFile(original) as a:
            for path in [f, "rules.json"]:
                assert a.read(path) == (SRC / "inputs" / path).read_bytes()
    chosen = pd.read_csv(
        SRC / "bundles" / (ds + "_selected.csv.gz"), keep_default_na=False, dtype=str
    ).to_numpy()
    lookup = z["lookup"]
    assert chosen.shape == lookup.shape and np.array_equal(chosen == "", lookup == 0)
    assert np.all(np.diff((lookup > 0).astype(int), axis=1) <= 0) and np.all(z["vectors"][0] == 0)
    r, c = np.nonzero(lookup)
    rows = lookup[r, c]
    ids = chosen[r, c]
    unique, back = np.unique(ids, return_inverse=True)
    pointer = np.zeros(len(unique), dtype="int32")
    pointer[back] = rows
    assert np.array_equal(pointer[back], rows)
    assert np.array_equal(np.sort(pointer), np.arange(1, len(z["vectors"])))
    with (root / "emb" / "hid_index.json").open() as f:
        index = json.load(f)
    source = np.array([index[x] for x in unique])
    del index
    matrix = np.load(root / "emb" / "gte.npy", mmap_mode="r")
    order = np.argsort(source)
    for part in np.array_split(order, 64):
        assert np.array_equal(matrix[source[part]], z["vectors"][pointer[part]])
    del matrix

    def selected(file, cols):
        df = pd.read_parquet(root / (file + ".parquet"), columns=["hid"] + cols)
        assert not df.hid.duplicated().any()
        return df[df.hid.isin(unique)].set_index("hid").loc[unique]

    h = selected("headlines", ["ticker", "date", "text"])
    b = selected("relevance", ["affected", "duration", "relevance", "parse_ok"])
    assert b.parse_ok.eq(1).all() and b.relevance.ge(5).all()
    targets = k.ticker.to_numpy()[r]
    origins = h.ticker.to_numpy()[back]

    def canonical(x):
        return str(x).strip().lstrip("$").upper()

    affected = [set(map(canonical, re.split(r"[,，、;；|]", s))) for s in b.affected]
    member = np.array([canonical(t) in affected[j] for t, j in zip(targets, back)])
    same = origins == targets
    assert (same | member).all()
    pub = h.date.to_numpy().astype("datetime64[D]").astype("i8")[back]
    t = k["T"].to_numpy().astype("datetime64[D]").astype("i8")
    d = k.D.to_numpy().astype("datetime64[D]").astype("i8")
    hi = t
    assert (pub <= t[r]).all() and (pub < d[r]).all()
    assert np.all(pub + b.duration.to_numpy()[back] >= hi[r])
    score = b.relevance.to_numpy()[back]
    assert not np.any((np.diff(r) == 0) & (np.diff(score) > 0))
    assert not pd.DataFrame(dict(row=r, day=pub, text=h.text.to_numpy()[back])).duplicated().any()
    result = dict(
        samples=len(k),
        slots=len(r),
        unique_vectors=len(unique),
        nonmatching_vectors=0,
        empty=int((chosen[:, 0] == "").sum()),
        non_source=int((~same).sum()),
        source_not_in_affected=int((~member).sum()),
        after_T=int((pub > t[r]).sum()),
        after_T_samples=len(np.unique(r[pub > t[r]])),
        on_or_beyond_D=0,
        same_as_original_zip=bool(original),
    )
    print(m, result, flush=True)
    (HERE / (m + "_news.json")).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    for m in ["US", "CN"]:
        check_price(m)
        check_news(m)
