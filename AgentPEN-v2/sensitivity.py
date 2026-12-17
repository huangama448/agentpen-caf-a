"""How frequently does a fixed dev input swap change the selected models' decisions?"""

from pathlib import Path
import argparse, csv
import numpy as np
import torch
from train import HERE, MARKETS, batch, load, restore


@torch.no_grad()
def measure(root, seed, ds, d, meta):
    model, info = restore(root / ds / f"seed_{seed}")
    assert info["dataset"] == ds and info["data_sha"] == meta["data_sha256"]
    active = np.flatnonzero((d["split"] == 1) & (d["lookup"][:, 0] > 0))
    other = np.roll(active, 1 + len(active) // 2)
    assert not np.any(active == other)
    stats = []
    for i in range(0, len(active), 192):
        a = batch(d, active[i : i + 192])
        b = batch(d, other[i : i + 192])
        assert a["valid"].all() and b["valid"].all()

        def prob(x, e):
            return model.predict(x["price"], e["news"], e["mask"], valid=x["valid"])[0][:, 1]

        base = prob(a, a)
        stats.append(torch.stack([base, prob(b, a), prob(a, b)]))
    p = torch.cat(stats, 1).numpy()
    result = {
        "dataset": ds,
        "seed": seed,
        "dev_nonempty": p.shape[1],
        "original_up": int((p[0] > 0.5).sum()),
    }
    for i, label in [(1, "price_and_history"), (2, "news_and_mask")]:
        result[label + "_flips"] = int(((p[0] > 0.5) != (p[i] > 0.5)).sum())
        result[label + "_mean_abs_delta"] = float(np.mean(abs(p[0] - p[i])))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--out", type=Path, default=HERE / "diagnostics/sensitivity.csv")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = []
    for ds in MARKETS:
        d, k, meta = load(ds)
        for i in args.seeds:
            row = measure(args.runs, i, ds, d, meta)
            print(row, flush=True)
            rows.append(row)
        del d
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
