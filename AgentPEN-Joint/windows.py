"""Prepare every complete five-day price window, and Qwen score summaries before retrieval."""

import numpy as np
import pandas as pd
import argparse, json, hashlib
from pathlib import Path
from source_data.data import read_news

H = Path(__file__).resolve().parent
REF = json.loads((H / "paper.json").read_text())
DS = list(REF)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dates(x):
    return np.asarray(x, dtype="datetime64[D]").astype("i")


def get(src, ds):
    if ds == DS[0]:
        a = src / "score/input"
        raw = a / "AgentPEN-US_Qwen3-4B.parquet"
        pr = a / "AP_prices.parquet"
        news = pd.read_parquet(raw)
        assert np.array_equal(news.published_utc > news.date, news.misdated_future)
        news = news[~news.misdated_future].reset_index(drop=True)
        assert (news.published_utc <= news.date).all() and news.hid.is_unique
    else:
        a = src / "artifacts" / ds[-2:]
        raw = a / "relevance.parquet"
        pr = a / "prices.parquet"
        news = read_news(a)
    price = pd.read_parquet(pr).sort_values(["ticker", "date"]).reset_index(drop=True)
    assert not price.duplicated(["ticker", "date"]).any()
    return (
        price,
        news,
        dict(prices=sha(pr), scores=sha(raw), news=len(news), symbols=price.ticker.nunique()),
    )


def prices(p, ds):
    if ds == DS[0]:
        return p[["movement", "high_rel", "low_rel"]].to_numpy("d")
    z = p[["adjclose", "high", "low"]].to_numpy("d")
    z[:, 1:] *= (p.adjclose / p.close).values[:, None]
    z = z / np.roll(z[:, 0], 1)[:, None] - 1
    z[p.ticker.values != np.roll(p.ticker.values, 1)] = np.nan
    return z


def build(src, ds):
    p, n, info = get(src, ds)
    px = prices(p, ds)
    date = dates(p.date)
    dates_n = dates(n.date)
    q = n.relevance.values.astype("i")
    assert np.array_equal(q, n.relevance) and q.min() >= 0 and q.max() <= 10
    by = n.groupby("ticker").indices
    rows = []
    for ticker, ix in p.groupby("ticker").indices.items():
        t = ix[5:-1]
        if not len(t):
            continue
        block = np.arange(-4, 1)
        ok = np.isfinite(px[t[:, None] + block]).all((1, 2)) & np.isfinite(px[t + 1, 0])
        t = t[ok]
        d = date[t + 1]
        r = px[t + 1, 0] * 100
        frame = dict(
            ticker=np.repeat(ticker, len(t)), row=t, T=date[t], D=d, ret=r, y=(r > 0).astype("i")
        )
        ind = by.get(ticker, np.array([], dtype="i"))
        ind = ind[np.argsort(dates_n[ind], kind="stable")]
        nd = dates_n[ind]
        scores = q[ind]
        for mode in ["next", "same", "calendar", "strict5"]:
            if mode == "next":
                edges = date[t[:, None] + np.arange(-5, 1)]
            if mode == "same":
                edges = date[t[:, None] + np.arange(-5, 1)] + 1
            if mode == "calendar":
                edges = date[t][:, None] + np.arange(-4, 2)
            if mode == "strict5":
                edges = date[t][:, None] + np.arange(-5, 1)
            ixh = np.searchsorted(nd, edges)
            counts = np.diff(ixh, axis=1)
            lo = ixh[:, 0]
            hi = ixh[:, -1]
            high = np.r_[0, (scores >= 5).cumsum()]
            mx = np.full(len(t), -1, "i")
            f5 = mx.copy()
            f1 = mx.copy()
            for k in range(11):
                c = np.r_[0, (scores == k).cumsum()]
                mx[c[hi] > c[lo]] = k
                l = ixh[:, :5]
                for top, dest in [(5, f5), (1, f1)]:
                    dest[(c[np.minimum(l + top, ixh[:, 1:])] > c[l]).any(1)] = k
            for name, values in dict(
                total=hi - lo,
                minimum=counts.min(1),
                active=(counts > 0).sum(1),
                recent=counts[:, -1],
                passing=high[hi] - high[lo],
                q=mx,
                first5=f5,
                first1=f1,
            ).items():
                frame[mode + "_" + name] = values.astype(np.int32)
        rows.append(pd.DataFrame(frame))
    data = pd.concat(rows, ignore_index=True)
    for day in ["T", "D"]:
        data[day] = data[day].to_numpy().astype("datetime64[D]").astype(str)
    data = data[(data.D >= REF[ds]["dates"][0]) & (data["T"] < REF[ds]["dates"][-1])]
    data.to_parquet(H / "data" / f"{ds}_windows.parquet", index=False, compression="zstd")
    info.update(windows=len(data), data_sha256=sha(H / "data" / f"{ds}_windows.parquet"))
    (H / "audit" / f"{ds}_universe.json").write_text(json.dumps(info, indent=2))
    print(ds, info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    a = p.parse_args()
    for ds in DS:
        build(a.source, ds)
