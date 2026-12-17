"""Build a set of time-eligible candidates per prediction, independent of labels."""

from pathlib import Path
import json, hashlib, argparse
import pandas as pd
import numpy as np
from source_data.data import read_news, NewsMemory
from source_data.features import fingerprint

AP = "AgentPEN-US"
HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def make(ds, inp, artifacts, v2):
    key = HERE / "inputs" / f"{ds}_diagnostic_keys.csv"
    ids = pd.read_csv(key, keep_default_na=False)
    assert not ids.duplicated(["ticker", "D"]).any() and (ids["T"] < ids.D).all()
    info = dict(dataset=ds, n=len(ids), keys_sha=digest(key), candidate_max=30, min_score=4)
    if ds == AP:
        a = inp / "AgentPEN-US_Qwen3-4B.parquet"
        info["annotations_sha"] = digest(a)
        source = pd.read_parquet(a)
        assert ids.equals(
            pd.read_csv(inp / "sample_keys.csv", keep_default_na=False).drop(columns="sample_index")
        )
        assert source.hid.is_unique and source.parse_ok.all()
        assert source.relevance.between(0, 10).all() and source.duration.between(0, 30).all()
        assert (source.misdated_future == (source.published_utc > source.date)).all()
        info.update(
            annotations=len(source),
            future_removed=int(source.misdated_future.sum()),
            different_future_titles=int(source.loc[source.misdated_future, "text"].nunique()),
        )
        news = source.loc[~source.misdated_future].copy().reset_index(drop=True)
        tm = pd.to_datetime(news.created_at, format="%a, %d %b %Y %H:%M:%S GMT", utc=True)
        local = tm.dt.tz_convert("America/New_York")
        safe = (
            local.dt.normalize() + pd.to_timedelta((local.dt.hour >= 16).astype(int), unit="D")
        ).dt.strftime("%Y-%m-%d")
        news["date"] = np.where(news.date >= safe, news.date, safe)
        info["postclose_shifted"] = int(
            (news.date.to_numpy() != source.loc[~source.misdated_future, "date"].to_numpy()).sum()
        )
        pr = inp / "AP_prices.parquet"
        info["prices_sha"] = digest(pr)
        p = pd.read_parquet(pr).sort_values(["ticker", "date"]).reset_index(drop=True)
        idx = pd.MultiIndex.from_frame(p[["ticker", "date"]])
        t = idx.get_indexer(pd.MultiIndex.from_arrays([ids.ticker, ids["T"]]))
        d = idx.get_indexer(pd.MultiIndex.from_arrays([ids.ticker, ids.D]))
        assert (t >= 0).all() and (d == t + 1).all()
        ret = p.movement.values[d]
        assert np.array_equal(ret > 0, ids.y) and ((ret >= 0.00705) | (ret <= -0.006468)).all()
        window = t[:, None] + np.arange(-4, 1)
        valid = (window >= 0) & (p.ticker.values[window] == ids.ticker.values[:, None])
        price = p[["movement", "high_rel", "low_rel"]].to_numpy("f")[window]
        price[~valid] = 0
        assert np.isfinite(price).all() and valid[:, -2:].all()
        info["high_low_not_bracketing_movement"] = int(
            ((p.high_rel < p.movement) | (p.low_rel > p.movement)).sum()
        )
    else:
        root = artifacts / ds[-2:]
        info["annotations_sha"] = digest(root / "relevance.parquet")
        meta = json.loads((v2 / "bundles" / f"{ds}.json").read_text())
        assert meta["annotations"] == info["annotations_sha"] and meta["keys_sha256"] == digest(key)
        assert digest(v2 / "bundles" / f"{ds}.npz") == meta["data_sha256"]
        with np.load(v2 / "bundles" / f"{ds}.npz") as z:
            price, valid = z["price"], z["valid"]
            assert np.array_equal(z["y"], ids.y)
        news = read_news(root)
        info.update(annotations=len(news))
    print(ds, "read", len(news), flush=True)
    days = ids["T"].values.astype("datetime64[D]").astype(int)
    mem = NewsMemory(news, ids.ticker.unique(), threshold=4)
    rows = np.full((len(ids), 30), -1, "i")
    for ticker, g in ids.groupby("ticker"):
        order = g.sort_values("T").index
        for i, sel in zip(
            order, mem.windows(ticker, ((days[j], None) for j in order), 30), strict=True
        ):
            rows[i, : len(sel)] = sel
    ii, jj = np.nonzero(rows >= 0)
    assert np.all(mem.days[rows[ii, jj]] <= days[ii]) and np.all(
        mem.expires[rows[ii, jj]] >= days[ii]
    )
    selected, inv = np.unique(rows[ii, jj], return_inverse=True)
    candidates = np.zeros_like(rows)
    candidates[ii, jj] = inv + 1
    h = (
        news.iloc[selected][["hid", "date", "ticker", "text", "relevance", "duration"]]
        .copy()
        .reset_index(drop=True)
    )
    score = np.r_[0, h.relevance.values].astype("f")
    base = np.where(score[candidates[:, :10]] >= 5, candidates[:, :10], 0)
    info.update(
        candidate_slots=len(ii),
        items=len(h),
        texts=h.text.nunique(),
        after_T=0,
        short=int((~valid).any(1).sum()),
        empty_raw=int((base[:, 0] == 0).sum()),
    )
    h.index += 1
    h.index.name = "article"
    h.to_parquet(HERE / "cache" / f"{ds}_articles.parquet", index=True)
    np.savez(
        HERE / "cache" / f"{ds}_windows.npz",
        candidates=candidates,
        score=score,
        price=price,
        valid=valid,
    )
    print(ds, "candidate articles", len(h), "unique texts", h.text.nunique(), flush=True)
    if ds != AP:
        old = pd.read_csv(v2 / "bundles" / f"{ds}_selected.csv.gz", keep_default_na=False).values
        assert np.array_equal(np.concatenate([[""], h.hid.values])[base], old)
        info["raw_v2_identical"] = True
        idx = json.loads((root / "emb/hid_index.json").read_text())
        locs = np.array([idx[k] for k in news.hid])
        assert (
            fingerprint(news.iloc[np.argsort(locs)])
            == meta["source_gte"]["headline_hid_text_sha256"]
        )
        mat = np.load(root / "emb/gte.npy", mmap_mode="r")
        vec = np.zeros((len(h) + 1, 1024), "float16")
        vec[1:] = mat[locs[selected]]
        assert np.isfinite(vec).all()
        info["embedding"] = meta["source_gte"]
        np.save(HERE / "cache" / f"{ds}_gte.npy", vec)
    (HERE / "audit" / f"{ds}_source.json").write_text(json.dumps(info, indent=2))
    print(ds, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for x in ["input", "artifacts", "v2"]:
        parser.add_argument("--" + x, type=Path, required=True)
    args = parser.parse_args()
    for ds in [AP, "CMIN-US", "CMIN-CN"]:
        make(ds, args.input, args.artifacts, args.v2)
