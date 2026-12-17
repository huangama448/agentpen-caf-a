"""Count candidate price windows before buying any news annotations."""

import argparse
from pathlib import Path
import json

import pandas as pd

from .data import records

TABLE1 = {
    "AgentPEN-US": [4971, 671, 984],
    "CMIN-US": [5633, 586, 862],
    "CMIN-CN": [3506, 821, 1040],
}


def audit(prices, dataset):
    empty = pd.DataFrame(columns="hid ticker date text relevance duration affected".split())
    market = "AgentPEN-US" if dataset == "AgentPEN-US" else "CMIN"
    rows, counts = records(prices, empty, market=market)
    counts.update(dataset=dataset, price_tickers=int(prices.ticker.nunique()))
    counts["splits"] = {}
    for split, expected in zip(["train", "val", "test"], TABLE1[dataset]):
        rs = [r for r in rows if r.split == split]
        counts["splits"][split] = dict(
            candidate_windows=len(rs),
            tickers=len({r.ticker for r in rs}),
            up=sum(r.y for r in rs),
            paper_table1=expected,
        )
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--dataset", required=True, choices=TABLE1)
    a = ap.parse_args()
    print(json.dumps(audit(pd.read_parquet(a.root / "prices.parquet"), a.dataset), indent=2))


if __name__ == "__main__":
    main()
