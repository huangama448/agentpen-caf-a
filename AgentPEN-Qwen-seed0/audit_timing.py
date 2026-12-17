"""Measure the effect of treating file dates as publication dates. No model uses future rows."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from candidates import HERE, AP, NewsMemory


def audit(inp):
    full = pd.read_parquet(inp)
    ids = pd.read_csv(HERE / "inputs" / f"{AP}_diagnostic_keys.csv", keep_default_na=False)
    bad = full.misdated_future.values
    when = ids["T"].to_numpy("datetime64[D]").astype(int)
    mem = NewsMemory(full, ids.ticker.unique(), threshold=5)
    wrong = np.zeros(len(ids), "i")
    wrong_source = np.zeros(len(ids), "i")
    total = np.zeros(len(ids), "i")
    for symbol, g in ids.groupby("ticker"):
        order = g.sort_values("T").index
        for i, sel in zip(
            order, mem.windows(symbol, ((when[r], None) for r in order), 10), strict=True
        ):
            wrong[i] = int(bad[sel].sum())
            wrong_source[i] = int((bad[sel] & (mem.sources[sel] == symbol)).sum())
            total[i] = len(sel)
    h = pd.read_parquet(HERE / "cache" / f"{AP}_articles.parquet")
    assert not set(h.hid) & set(full.hid[bad])
    with np.load(HERE / "cache" / f"{AP}_windows.npz") as data:
        clean = (data["score"][data["candidates"][:, :10]] >= 5).sum(1)
    z = ids[["ticker", "T", "D", "split"]].copy()
    z["unclean_count"] = total
    z["future_used_if_unclean"] = wrong
    z["future_same_symbol_if_unclean"] = wrong_source
    z["clean_count"] = clean
    z.to_csv(HERE / "audit" / "AP_time.csv.gz", index=False)
    rows = []
    for split, g in z.groupby("split", sort=False):
        rows.append(
            dict(
                split=split,
                n=len(g),
                future_samples=int((g.future_used_if_unclean > 0).sum()),
                future_slots=int(g.future_used_if_unclean.sum()),
                all_slots=int(g.unclean_count.sum()),
                empty_after_cleaning=int((g.clean_count == 0).sum()),
            )
        )
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(HERE / "audit" / "AP_time_summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    audit(p.parse_args().input)
