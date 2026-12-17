"""Test score diagnostics. Expected counts integrate over uniform within-session subsampling."""

from windows import *
from source_data.data import affected_set
import sys

BINS = ["0", "1–3", "4–6", "7–8", "9–10"]


def extract(src):
    for ds in DS:
        a = src / "artifacts" / ds[-2:]
        if ds == DS[0]:
            n = pd.read_parquet(src / "score/input/AgentPEN-US_Qwen3-4B.parquet")
            n = n[~n.misdated_future]
            p = pd.read_parquet(src / "score/input/AP_prices.parquet")
        else:
            p = pd.read_parquet(a / "prices.parquet")
            n = pd.read_parquet(
                a / "headlines.parquet", columns=["hid", "ticker", "date"]
            ).merge(
                pd.read_parquet(a / "relevance.parquet", columns=["hid", "relevance"]),
                on="hid",
                validate="1:1",
            )
        p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
        t = pd.read_csv(H / "data" / f"{ds}_keys.csv", keep_default_na=False)
        t = t[t.split == "test"].reset_index(drop=True)
        w = pd.read_parquet(H / "data" / f"{ds}_windows.parquet")
        ids = t.merge(
            w[["ticker", "D", "row"]], on=["ticker", "D"], validate="1:1"
        ).row.values
        assert (p.date.values[ids] == t["T"]).all()
        times = dates(p.date)
        nd = dates(n.date)
        q = n.relevance.values.astype(int)
        by = n.groupby("ticker").indices
        hist = np.zeros((len(t), 5, 11), np.int32)
        for sym, j in t.groupby("ticker").indices.items():
            order = by[sym]
            order = order[np.argsort(nd[order], kind="stable")]
            edges = np.searchsorted(nd[order], times[ids[j, None] + np.arange(-5, 1)])
            cnt = np.vstack(
                [np.zeros(11, dtype=int), np.eye(11, dtype=int)[q[order]].cumsum(0)]
            )
            hist[j] = np.diff(cnt[edges], axis=1)
        assert np.array_equal(hist.sum((1, 2)), t.next_total)
        assert np.array_equal(
            (hist.sum(1) > 0).astype(int).__mul__(np.arange(11)).max(1), t.next_q
        )
        np.savez_compressed(
            H / "audit" / f"{ds}_histogram.npz",
            hist=hist,
            raw=np.bincount(q, minlength=11),
        )


def evaluate(ds):
    k = pd.read_csv(H / "data" / f"{ds}_keys.csv", keep_default_na=False)
    t = k[k.split == "test"].reset_index(drop=True)
    n = len(t)
    x = abs(t.ret.values)
    hist = np.load(H / "audit" / f"{ds}_histogram.npz")
    h = hist["hist"]
    assert np.array_equal(h.sum((1, 2)), t.next_total)
    counts = h.sum(2)
    out = []
    for cap in [1, 5, 10, "all"]:
        # P(max <= k) = product of C(n_leq,k_draw)/C(n_total,k_draw) over five days.
        if cap == "all":
            b = np.digitize(t.next_q, [0, 3, 6, 8], right=True)
            mass = np.eye(5)[b]
        else:
            leq = h.cumsum(-1)[:, :, [0, 3, 6, 8, 10]]
            F = np.ones_like(leq, dtype=float)
            for j in range(cap):
                F *= np.where(
                    counts[:, :, None] > j,
                    np.maximum(0, leq - j) / np.maximum(1, counts[:, :, None] - j),
                    1.0,
                )
            mass = np.diff(F.prod(1), axis=1, prepend=0.0)
        assert np.allclose(mass.sum(1), 1) and mass.min() >= -1e-12
        for j, b in enumerate(BINS):
            a = mass[:, j]
            out.append(
                dict(
                    dataset=ds,
                    per_day=cap,
                    bucket=b,
                    expected_n=a.sum(),
                    share=a.mean(),
                    mean_abs_pct=(a @ x) / a.sum() if a.sum() else None,
                    paper_pct=REF[ds]["bars"][j],
                )
            )
    ret = pd.read_csv(H / "retrospective" / f"{ds}_keys.csv", keep_default_na=False)
    r = ret[ret.split == "test"]
    t2 = pd.read_parquet(H / "retrospective" / f"{ds}_scoring.parquet")
    t2 = t2[t2["sample"].isin(r.index)]
    single = pd.read_parquet(H / "data" / f"{ds}_chosen.parquet")
    single = single[single["sample"].isin(k[k.split == "test"].index)]
    full = []
    for group, a in [
        ("all_valid_feed", hist["raw"]),
        ("test_window_occurrences", h.sum((0, 1))),
        ("test_window_max", np.bincount(t.next_q, minlength=11)),
        ("test_selected_slots", np.bincount(single.q.astype(int), minlength=11)),
        ("posthoc_raw_occurrences", np.bincount(t2.qwen, minlength=11)),
        ("posthoc_mapped_occurrences", np.bincount(t2.mapped, minlength=11)),
        ("posthoc_raw_max", np.bincount(r.qwen_max, minlength=11)),
        (
            "posthoc_mapped_max",
            np.bincount(np.array([0, 2, 5, 8, 10])[r.bucket], minlength=11),
        ),
    ]:
        for j, v in enumerate(a):
            full.append(
                dict(dataset=ds, scope=group, score=j, n=int(v), share=v / a.sum())
            )
    print(
        ds,
        "total mean",
        x.mean(),
        "expected in buckets at 5",
        np.array([r["expected_n"] for r in out if r["per_day"] == 5]).round(3),
        flush=True,
    )
    return out, full


if __name__ == "__main__":
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]))
    z = [evaluate(ds) for ds in DS]
    for j, name in enumerate(["daily_caps", "score_histograms"]):
        pd.DataFrame([r for s in z for r in s[j]]).to_csv(
            H / "audit" / f"{name}.csv", index=False
        )
