"""Reproduce one held-out prediction and inspect the news and time weights."""

from train import load, restore, HERE, MARKETS, batch
import csv, json, torch, gzip, argparse
from pathlib import Path
import numpy as np


@torch.no_grad()
def explain(dataset, split, seed, root, ticker=None, day=None):
    d, rows, meta = load(dataset)
    net, info = restore(root / dataset / f"seed_{seed}")
    assert (
        info["data_sha"] == meta["data_sha256"]
        and info["keys_sha"] == meta["keys_sha256"]
        and info["dataset"] == dataset
        and info["seed"] == seed
    )
    ix = [
        i
        for i, r in enumerate(rows)
        if r["split"] == split
        and (not ticker or ticker == r["ticker"])
        and (not day or day == r["D"])
    ]
    if not ix:
        raise ValueError("No sample matches the split, ticker and forecast day")
    pos = ix[0]
    r = rows[pos]
    with gzip.open(HERE / "bundles" / f"{dataset}_selected.csv.gz", "rt", encoding="utf8") as f:
        hids = next(x for j, x in enumerate(csv.DictReader(f)) if j == pos)
    count = int((d["lookup"][pos] != 0).sum())
    assert count == sum(bool(h) for h in hids.values())
    args = batch(d, np.full(count + 1, pos))
    for i in range(count):
        args["mask"][i + 1, i] = False
    est, time, att = net.predict(**args)
    assert torch.isfinite(est).all()
    p = float(est[0, 1])
    weights = att[0, args["valid"][0]].mean(0)
    evidence = [
        dict(
            id=hids[f"h{i}"],
            attention_mean=float(weights[i]),
            p_up_without=float(est[i + 1, 1]),
            delta_if_removed=float(est[i + 1, 1]) - p,
        )
        for i in range(count)
    ]
    return dict(
        dataset=dataset,
        seed=seed,
        stock=r["ticker"],
        as_of=r["T"],
        forecast_date=r["D"],
        split=split,
        p_up=p,
        prediction=int(p > 0.5),
        time_weights=time[0].tolist(),
        news=evidence,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("dataset", choices=MARKETS)
    a.add_argument("--runs", type=Path, default=HERE / "runs")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--split", choices=["dev", "test"], default="dev")
    a.add_argument("--ticker")
    a.add_argument("--day")
    args = a.parse_args()
    torch.set_num_threads(2)
    result = explain(args.dataset, args.split, args.seed, args.runs, args.ticker, args.day)
    print(json.dumps(result, ensure_ascii=False, indent=2))
