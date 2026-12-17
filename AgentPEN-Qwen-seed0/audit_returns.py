"""Compare achievable ranges of absolute returns with the discussion of Fig. 7, without fitting."""

from pathlib import Path
import json, argparse
import pandas as pd
import numpy as np
from candidates import HERE, AP


def investigate(ap_price, artifacts):
    out = []
    for ds in [AP, "CMIN-US", "CMIN-CN"]:
        keys = pd.read_csv(HERE / "inputs" / f"{ds}_diagnostic_keys.csv", keep_default_na=False)
        if ds == AP:
            p = pd.read_parquet(ap_price).set_index(["ticker", "date"]).movement
        else:
            p = (
                pd.read_parquet(artifacts / ds[-2:] / "prices.parquet")
                .sort_values(["ticker", "date"])
                .set_index(["ticker", "date"])
                .adjclose
            )
        at = lambda day: p.reindex(pd.MultiIndex.from_arrays([keys.ticker, keys[day]])).values
        returns = at("D") if ds == AP else at("D") / at("T") - 1
        assert np.isfinite(returns).all() and np.array_equal(returns > 0, keys.y)
        z = pd.DataFrame(
            {
                "ticker": keys.ticker,
                "T": keys["T"],
                "D": keys.D,
                "split": keys.split,
                "label": keys.y,
                "return_D": returns,
            }
        )
        z.to_csv(HERE / "audit" / f"{ds}_returns.csv.gz", index=False)
        for split, g in z.groupby("split", sort=False):
            v = np.abs(g.return_D.values) * 100
            out.append(
                dict(
                    dataset=ds,
                    split=split,
                    n=len(g),
                    up=int(g.label.sum()),
                    min_abs_pct=v.min(),
                    mean_abs_pct=v.mean(),
                    median_abs_pct=np.median(v),
                    max_abs_pct=v.max(),
                )
            )
    pd.DataFrame(out).to_csv(HERE / "audit" / "abs_returns.csv", index=False)
    print(pd.DataFrame(out).query('split=="test"').to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ap_price", type=Path)
    p.add_argument("artifacts", type=Path)
    a = p.parse_args()
    investigate(a.ap_price, a.artifacts)
