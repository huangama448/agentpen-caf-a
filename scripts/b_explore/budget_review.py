"""B's CPU-only fixed-quota selection experiment on frozen prediction files."""

import argparse
from datetime import datetime, timezone
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.b_explore import budget_inputs as src

PCTS = (1, 2, 5, 10, 20, 50)
SEED = 2026
REPS = 2000
FAMILIES = ("D", "flip")
BASE = "confidence"


def save(df, path):
    if path.suffix == ".gz":
        with gzip.GzipFile(filename=str(path), mode="wb", mtime=0, compresslevel=6) as f:
            df.to_csv(f, index=False, encoding="utf-8-sig", lineterminator="\n")
    else:
        df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def output(name, mode):
    src.require(
        name.isascii() and name.replace("-", "").replace("_", "").isalnum(), "Use a single run name"
    )
    dest = src.ROOT / "bc_results" / name
    dest.mkdir(parents=True, exist_ok=False)
    print("Output", dest.relative_to(src.ROOT), flush=True)
    metadata = dict(
        start_utc=datetime.now(timezone.utc).isoformat(),
        command=["python", "scripts/b_explore/budget_review.py", mode, name],
        python=platform.python_version(),
        platform=platform.system() + " " + platform.machine(),
        versions={p: version(p) for p in ("pandas", "numpy", "pyarrow", "matplotlib")},
        commit=src.git("rev-parse", "HEAD").decode().strip(),
        code_sha256={p.name: src.sha(p) for p in (Path(__file__), Path(src.__file__))},
        a_scores=src.A_REF if mode != "calls" else None,
        b_base=src.B_REF,
        v2_package_sha256=src.ZIP_SHA if mode != "budget" else None,
        budgets_pct=PCTS if mode != "calls" else None,
        bootstrap={"seed": SEED, "pairs": REPS} if mode == "budget" else None,
    )
    (dest / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return dest


def quota(n, pct):
    return (n * pct + 99) // 100


def rank(x, method):
    """Input is sorted on hid, so stable sort preserves tie order."""
    src.require(x.index.is_monotonic_increasing and x.index.is_unique, "Unsorted or duplicate IDs")
    return np.argsort(-x[method].to_numpy(float), kind="stable")


def assess(x, market, family, chosen=None, pcts=PCTS):
    """Only model rankings get individual selections. Random uses exact expectations."""
    methods = [BASE] + (["probe"] if family == "v2" else [a + "_" + family for a in src.METHODS])
    orders = {a: rank(x, a) for a in methods}
    n = len(x)
    y = x.flip.to_numpy()
    h = x.highD.to_numpy()
    tokens = x.tok.to_numpy() if "tok" in x else None
    total, high = int(y.sum()), int(h.sum())
    src.require(total > 0 and high > 0, "Undefined recall")
    rows = []
    for pct in pcts:
        k = quota(n, pct)
        for method in methods + ["random"]:
            if method == "random":
                hit = k * total / n
                hi = k * high / n
                tok = k * tokens.mean() if tokens is not None else None
            else:
                ix = orders[method][:k]
                hit = int(y[ix].sum())
                hi = int(h[ix].sum())
                tok = float(tokens[ix].sum()) if tokens is not None else None
                if chosen is not None:
                    chosen.extend(
                        (market, family, pct, method, j, hid) for j, hid in enumerate(x.index[ix], 1)
                    )
            row = dict(
                market=market,
                score_family=family,
                budget_pct=pct,
                method=method,
                n=n,
                k=k,
                total_flip=total,
                total_highD=high,
                hits_flip=hit,
                hits_highD=hi,
                precision_flip=hit / k,
                recall_flip=hit / total,
                precision_highD=hi / k,
                recall_highD=hi / high,
                agree_with_Q=1 - (total - hit) / n,
                random_exact_expectation=method == "random",
            )
            if tokens is not None:
                row.update(
                    token_est=tok,
                    token_per_flip_est=tok / hit if hit else None,
                    token_share_of_full_est=tok / tokens.sum(),
                )
            rows.append(row)
    return rows


def bootstrap_delta(y, orders, weights, k):
    """Select k items in each resampled ranking, including repeats up to the cutoff."""
    denom = weights @ y
    if not denom:
        return np.nan

    def hits(order):
        count = weights[order]
        take = np.clip(k - count.cumsum() + count, 0, count)
        return take @ y[order]

    return (hits(orders[0]) - hits(orders[1])) / denom


def paired(x, market, method, reps=REPS):
    n = len(x)
    k = quota(n, 5)
    y = x.flip.to_numpy(dtype=np.int64)
    orders = [rank(x, a) for a in (method, BASE)]
    rng = np.random.default_rng(SEED)
    vals = [
        bootstrap_delta(y, orders, np.bincount(rng.integers(n, size=n), minlength=n), k)
        for _ in range(reps)
    ]
    lo, hi = np.nanquantile(vals, [0.025, 0.975])
    counts = [int(y[ix[:k]].sum()) for ix in orders]
    return dict(
        market=market,
        score_family="v2" if method == "probe" else "D",
        method=method,
        base=BASE,
        n=n,
        k=k,
        total_flip=int(y.sum()),
        probe_hits=counts[0],
        base_hits=counts[1],
        delta_recall=(counts[0] - counts[1]) / y.sum(),
        lo=lo,
        hi=hi,
        valid=int(np.isfinite(vals).sum()),
        reps=reps,
        seed=SEED,
    )


def endpoints(x, market):
    return [
        dict(
            market=market,
            policy=name,
            n=len(x),
            k=len(x) * full,
            hits_flip=int(x.flip.sum()) * full,
            recall_flip=full,
            agree_with_Q=1 - x.flip.mean() * (1 - full),
            token_est=x.tok.sum() * full,
        )
        for full, name in enumerate(("none", "all"))
    ]


def curves(table, dest, market, cost):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
    key = "token_est" if cost else "budget_pct"
    colors = ["#153c6e", "#c65528", "#10807c", "#9362aa", "#d7a720", "#757575"]
    for target, ax in zip(FAMILIES, axes):
        df = table[(table.market == market) & (table.score_family == target)]
        for color, label, method in zip(
            colors,
            ["Layer 27 LR", "Low confidence", "Layer 27 MLP", "GTE", "Surface", "Random (expected)"],
            [
                "lr_L27_" + target,
                BASE,
                "mlp_L27_" + target,
                "gte_" + target,
                "surface_" + target,
                "random",
            ],
        ):
            g = df[df.method == method]
            xx = g[key] / (1000 if cost else 1)
            ax.plot(
                xx,
                g.recall_flip,
                marker="o",
                ms=4,
                color=color,
                ls="--" if method == "random" else "-",
                label=label,
            )
        ax.set_title("D score" if target == "D" else "Flip score", fontsize=12)
        ax.set_xlabel("Estimated generation tokens (thousands)" if cost else "Nominal budget")
        if not cost:
            ax.set_xscale("log")
            ax.set_xticks(PCTS, labels=[str(i) + "%" for i in PCTS])
            ax.minorticks_off()
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.24)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Share of answer changes captured")
    fig.suptitle(
        market + "  /  " + ("Estimated token use" if cost else "Equal headline quotas"),
        fontweight="bold",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9
    )
    fig.tight_layout(rect=[0, 0.12, 1, 0.99])
    fig.savefig(dest / (market + ".png"), dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "calls", "budget", "cost"])
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    mode = args.mode
    if (mode == "check") != (args.name is None):
        parser.error("Only check omits the run name")
    dest = output(args.name, mode) if args.name else None
    rows, selected, actual, intervals, limits, validation = [], [], [], [], [], []
    for m in src.SIZES:
        if mode == "calls":
            data, counts = src.actual(m)
            save(src.call_table(data, m), dest / (m + "_calls.csv.gz"))
            actual.append(counts)
            del data
            continue
        x, u = src.cohort(m), src.cohort(m, True)
        src.require(not x.index.isin(u.index).any(), m + " overlap")
        print(
            m,
            "8 score digests verified. Main",
            len(x),
            "flips",
            x.flip.sum(),
            "retest",
            len(u),
            "flips",
            u.flip.sum(),
            flush=True,
        )
        if mode == "check":
            continue
        if mode == "cost":
            data, counts = src.actual(m, with_scores=True)
            actual.append(counts)
            x["tok"] = src.audit(m, data, x, u)
            del data
            limits.extend(endpoints(x, m))
        for target in FAMILIES:
            rows.extend(assess(x, m, target, selected))
        if mode == "budget":
            rows.extend(assess(u, m, "v2", selected))
            for data, method, family in [(x, "lr_L27_D", "D"), (u, "probe", "v2")]:
                intervals.append(paired(data, m, method))
                print("5% paired:", json.dumps(intervals[-1]), flush=True)
                validation.extend(assess(data[data.split == "val"], m, family, pcts=[5]))
    if actual:
        save(pd.DataFrame(actual), dest / "actual_call_totals.csv")
    if not rows:
        return
    table = pd.DataFrame(rows)
    keys = ["market", "score_family", "budget_pct"]
    src.require(
        len(table) == (180 if mode == "budget" else 144)
        and not table.duplicated(keys + ["method"]).any(),
        "Incomplete cells",
    )
    src.require((table.groupby(keys).k.nunique() == 1).all(), "Unequal quotas")
    save(table, dest / "budget.csv")
    picked = pd.DataFrame(selected, columns=keys + ["method", "rank", "hid"])
    src.require(not picked.duplicated(keys + ["method", "hid"]).any(), "Duplicate selection")
    save(picked, dest / "simulated_selections.csv.gz")
    if intervals:
        save(pd.DataFrame(intervals), dest / "paired_5pct.csv")
        save(pd.DataFrame(validation), dest / "validation_5pct.csv")
    if limits:
        save(pd.DataFrame(limits), dest / "endpoints.csv")
    for m in src.SIZES:
        curves(table, dest, m, mode == "cost")
    print("Verified", len(rows), "budget rows and", len(picked), "ranked selections")
    print(table.query("score_family == 'D' and budget_pct == 5").to_string(index=False))


if __name__ == "__main__":
    main()
