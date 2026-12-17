"""Descriptive check of the score/absolute movement association, separate from all training."""

from pathlib import Path
import json, argparse
import numpy as np
import pandas as pd
from candidates import HERE, AP
from source_data.data import read_news


def check(ds, inputs, artifacts):
    r = json.loads((HERE / "inputs/rules.json").read_text())[ds]
    keys = pd.read_csv(HERE / "inputs" / f"{ds}_diagnostic_keys.csv", keep_default_na=False)
    if ds == AP:
        p = pd.read_parquet(inputs / "AP_prices.parquet")
        h = pd.read_parquet(inputs / "AgentPEN-US_Qwen3-4B.parquet")
        assert h.misdated_future.equals(h.published_utc > h.date)
        h = h[~h.misdated_future]
        assert (
            json.loads((HERE / "audit" / f"{ds}_source.json").read_text())["postclose_shifted"] == 0
        )
    else:
        p = pd.read_parquet(artifacts / ds[-2:] / "prices.parquet")
        h = read_news(artifacts / ds[-2:])
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = p.groupby("ticker")
    p["start"] = g.date.shift(4)
    p["D"] = g.date.shift(-1)
    p["T"] = p.date
    if ds == AP:
        p["abs_return"] = g.movement.shift(-1).abs()
    else:
        p["abs_return"] = abs(g.adjclose.shift(-1) / p.adjclose - 1)
    lo, hi = r["intervals"]["test"]
    sub = (
        p[
            (p[r["split_by"]] >= lo)
            & (p[r["split_by"]] < hi)
            & p.start.notna()
            & p.D.notna()
            & np.isfinite(p.abs_return)
        ]
        .copy()
        .reset_index(drop=True)
    )
    sub["max_qwen"] = -1
    ticker_news = {t: f for t, f in h.groupby("ticker")}
    for ticker, group in sub.groupby("ticker"):
        if ticker not in ticker_news:
            continue
        local = ticker_news[ticker].sort_values("date")
        date = local.date.values
        val = local.relevance.to_numpy()
        a = np.searchsorted(date, group.start.values)
        b = np.searchsorted(date, group["T"].values, side="right")
        sub.loc[group.index, "max_qwen"] = [
            int(np.max(val[s:e])) if s < e else -1 for s, e in zip(a, b)
        ]
    fixed = keys[keys.split == "test"]
    ref = fixed.merge(sub, on=["ticker", "T", "D"], validate="1:1", how="left")
    assert ref.max_qwen.notna().all()
    old = pd.read_csv(HERE / "audit" / f"{ds}_returns.csv.gz", keep_default_na=False)
    assert np.allclose(ref.abs_return.values, abs(old[old.split == "test"].return_D.values))
    out = []
    for tag, t in [
        ("fixed_test", ref),
        ("all_dates_same_test_tickers", sub[sub.ticker.isin(fixed.ticker)]),
    ]:
        for name, lower, upper in [
            ("no_title", -1, -1),
            ("0", 0, 0),
            ("1-3", 1, 3),
            ("4-6", 4, 6),
            ("7-8", 7, 8),
            ("9-10", 9, 10),
        ]:
            s = t[t.max_qwen.between(lower, upper)].abs_return
            out.append(
                dict(
                    dataset=ds,
                    scope=tag,
                    bucket=name,
                    n=len(s),
                    mean_abs_pct=100 * s.mean() if len(s) else None,
                )
            )
        assert sum(x["n"] for x in out if x["scope"] == tag) == len(t)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("artifacts", type=Path)
    a = p.parse_args()
    z = pd.DataFrame(
        [r for ds in [AP, "CMIN-US", "CMIN-CN"] for r in check(ds, a.input, a.artifacts)]
    )
    z.to_csv(HERE / "audit" / "buckets.csv", index=False)
    print(z[z.bucket.isin(["4-6", "7-8", "9-10"])].round(3).to_string(index=False))
