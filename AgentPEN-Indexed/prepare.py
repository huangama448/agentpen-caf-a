"""Prepare exact diagnostic keys. No label-dependent inclusion changes after loading keys."""

from pathlib import Path
import gc, hashlib, json, sys, argparse, time
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "AgentPEN"))
from agentpen.data import read_news, NewsMemory
from agentpen.features import fingerprint


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def prepare(m, root, out, keys):
    ds = "AgentPEN-US" if m == "AP" else "CMIN-" + m
    fn = keys / (ds + "_diagnostic_keys.csv")
    rule = json.loads((keys / "rules.json").read_text())[ds]
    ids = pd.read_csv(fn, keep_default_na=False)
    assert ids.dataset.eq(ds).all() and not ids.duplicated(["ticker", "D"]).any()
    assert ids.tier.eq(rule["source_tier"]).all()
    x = np.zeros((len(ids), 5, 3), "f")
    days = np.zeros((len(ids), 2), "i")
    p = pd.read_parquet(root / "prices.parquet").sort_values(["ticker", "date"])
    assert not p.duplicated(["ticker", "date"]).any()
    groups = {s: g for s, g in p.groupby("ticker")}
    short = []
    cross = 0

    def part(d):
        return next((k for k, (a, b) in rule["intervals"].items() if a <= d < b), None)

    for symbol, g in ids.groupby("ticker"):
        pp = groups[symbol]
        dt = pp.date.to_list()
        loc = {d: i for i, d in enumerate(dt)}
        if m == "AP":
            arr = pp[["movement", "high_rel", "low_rel"]].to_numpy(dtype=float)
            ret = arr[:, 0]
        else:
            val = pp[["adjclose", "high", "low"]].to_numpy(dtype=float)
            arr = np.full_like(val, np.nan)
            arr[1:] = val[1:] / val[:-1, :1] - 1
            ret = arr[:, 0]
        for r in g.itertuples():
            pos = loc[r.T]
            assert dt[pos + 1] == r.D
            assert part(getattr(r, rule["split_by"])) == r.split
            cross += int(part(r.T) != part(r.D))
            mv = ret[pos + 1]
            assert np.isfinite(mv) and (mv > 0) == bool(r.y)
            assert (
                mv >= rule["up_inclusive"] - 1e-12 if r.y else mv <= rule["down_inclusive"] + 1e-12
            )
            start = max(0 if m == "AP" else 1, pos - 4)
            seq = arr[start : pos + 1]
            assert len(seq) and np.isfinite(seq).all()
            x[r.Index, -len(seq) :] = seq
            if len(seq) < 5:
                short.append([symbol, r.T, 5 - len(seq)])
            day = lambda d: int(np.datetime64(d, "D").astype("i8"))
            # For US, news for the next market day include the intervening weekend.
            days[r.Index] = (
                [day(r.T), day(dt[start])] if m == "CN" else [day(r.D) - 1, day(r.D) - 5]
            )
            assert days[r.Index, 0] < day(r.D)
    rows = np.zeros((len(ids), 10), dtype=np.int32)
    audit = dict(
        dataset=ds,
        keys_sha256=sha(fn),
        price_sha256=sha(root / "prices.parquet"),
        matched=len(ids),
        tickers=int(ids.ticker.nunique()),
        boundaries_kept=cross,
        zero_left_padded=short,
        split_by=rule["split_by"],
        split=ids.groupby("split").y.agg(["size", "sum"]).to_dict("index"),
    )
    print("Prices checked", audit, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    if (root / "relevance.parquet").exists():
        news = read_news(root)
        print("News", len(news), flush=True)
        memory = NewsMemory(news, ids.ticker.unique())
        for s, g in ids.groupby("ticker"):
            indices = g.sort_values("D").index
            for i, selected in zip(indices, memory.windows(s, days[indices], 10), strict=True):
                for a in selected:
                    assert days[i, 1] <= memory.days[a] <= days[i, 0] <= memory.expires[a]
                rows[i, : len(selected)] = np.array(selected, dtype="i") + 1
        active = np.unique(rows[rows > 0])
        print("Selected", len(active), "unique, empty", int((rows[:, 0] == 0).sum()), flush=True)
        assert len(active) > 0
        hids = news.hid.to_numpy()
        keymap = np.concatenate([np.array([""]), hids])
        pd.DataFrame(keymap[rows], columns=[f"h{i}" for i in range(10)]).to_csv(
            out / (ds + "_selected.csv.gz"), index=False
        )
        del memory, keymap
        gc.collect()
        print("Waiting for full verified embedding store", flush=True)
        end = time.monotonic() + 3600
        while not (root / "emb" / "gte_meta.json").is_file():
            if time.monotonic() > end:
                raise TimeoutError("Missing embeddings")
            time.sleep(3)
        path = root / "emb"
        meta = json.loads((path / "gte_meta.json").read_text())
        ident = meta.get("identity", meta)
        idx = json.loads((path / "hid_index.json").read_text())
        mapping = np.asarray([idx[h] for h in hids])
        assert np.array_equal(np.sort(mapping), np.arange(len(news)))
        assert fingerprint(news.iloc[np.argsort(mapping)]) == ident["headline_hid_text_sha256"]
        full = np.load(path / "gte.npy", mmap_mode="r")
        assert full.shape == (len(news), 1024)
        matrix = np.zeros((len(active) + 1, 1024), dtype="float16")
        matrix[1:] = full[mapping[active - 1]]
        assert np.isfinite(matrix).all() and np.allclose(
            np.linalg.norm(matrix[1:].astype("f"), axis=1), 1, atol=0.003
        )
        rows = np.searchsorted(np.r_[0, active], rows).astype("i")
        audit.update(
            mode="full",
            gte=ident["model"],
            gte_revision=ident.get("resolved_revision"),
            selected_unique=len(active),
            headline_rows=len(news),
            empty=int((rows[:, 0] == 0).sum()),
            relevance_sha256=sha(root / "relevance.parquet"),
            data_hash=ident["headline_hid_text_sha256"],
        )
    else:
        assert m == "AP"
        matrix = np.zeros((1, 1024), dtype="float16")
        audit.update(mode="price_only_control", selected_unique=0, empty=len(ids))
    destination = out / (ds + ".npz")
    np.savez(
        destination,
        price=x,
        lookup=rows,
        vectors=matrix,
        y=ids.y.to_numpy("int64"),
        split=ids.split.map({"train": 0, "dev": 1, "test": 2}).to_numpy("int8"),
    )
    audit["bundle_sha256"] = sha(destination)
    (out / (ds + ".json")).write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(audit, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("market", choices=["US", "CN", "AP"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=BASE / "bundles")
    ap.add_argument("--keys", type=Path, default=BASE / "inputs")
    a = ap.parse_args()
    prepare(a.market, a.root, a.out, a.keys)
