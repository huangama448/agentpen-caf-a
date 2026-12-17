"""Compare aggregate Table 1 / Fig. 7 constraints, with NO output path to fitting."""

import itertools, json, sys
import numpy as np
import pandas as pd
from windows import H, DS, REF

O = H / "inverse"
O.mkdir(exist_ok=True)
SCHEMES = ("next", "same", "strict5", "calendar")
GATES = [
    (0.0, 0.0),
    (0.25, 0.25),
    (0.55, 0.5),
    (0.5, 0.5),
    (0.75, 0.75),
    (1.0, 1.0),
    (1.25, 1.25),
    (1.5, 1.5),
    (2.0, 2.0),
]
FILT = ["total", "minimum", "active", "recent", "passing"]
CODES = ["q", "first5", "first1"]
# Four monotone cut points place an integer score into one of the five buckets.
CUTS = np.array(list(itertools.product([0, 1, 2], [3, 4], [5, 6, 7], [8, 9])), int)
BASE = int(np.where((CUTS == [0, 3, 6, 8]).all(1))[0][0])
BUCKETS = ["0", "1-3", "4-6", "7-8", "9-10"]
MAP = np.array([np.digitize(np.arange(11), cuts, right=True) for cuts in CUTS])
WEIGHTS = np.eye(5)[MAP].transpose(1, 0, 2).reshape(11, -1)
MAXCUT = {"total": 350, "minimum": 60, "active": 5, "recent": 150, "passing": 300}


for name in ["total", "recent"]:
    for adj in ["market", "stock"]:
        MAXCUT[name + "_" + adj] = 350


def add_adjustments(df):
    # Ratios to trailing 60 sessions with at least 10 completed observations.
    # Today's counts do not enter their own denominator.
    for mode in SCHEMES:
        for var in ["total", "recent"]:
            key = mode + "_" + var
            x = df[key].values.astype("d")
            med = df.groupby("T")[key].mean().sort_index()
            rate = med.shift(1).rolling(60, min_periods=10).mean()
            market = df["T"].map(rate).values
            stock = (
                df.groupby("ticker", sort=False)[key]
                .transform(lambda g: g.shift(1).rolling(60, min_periods=10).mean())
                .values
            )
            for name, den in [("market", market), ("stock", stock)]:
                df[key + "_" + name] = np.nan_to_num(10 * x / np.maximum(den, 1), nan=0).astype("i")
    return df


def counts(hist):
    return hist[::-1].cumsum(0)[::-1]


def series(df, ds, mode, day, up, down, filters):
    ref = np.asarray(REF[ds]["counts"])
    nref = ref.sum(1)
    bounds = np.asarray(REF[ds]["dates"])
    phase = np.searchsorted(bounds, df[day].values, side="right") - 1
    y = df.y.values
    r = df.ret.values
    passed = (phase >= 0) & (phase < 3) & (df[mode + "_total"].values > 0)
    if up:
        passed &= (r >= up) | (r < -down)
    i = np.flatnonzero(passed)
    sub = phase[i] * 2 + 1 - y[i]
    jt = i[phase[i] == 2]
    for k in filters:
        x = np.minimum(df[mode + "_" + k].values, MAXCUT[k])
        g = x[i]
        upper = int(g.max() + 1)
        obs = counts(np.bincount(g * 6 + sub, minlength=6 * upper).reshape(-1, 6))
        n = obs.reshape(-1, 3, 2).sum(2)
        # Feasibility screen only on training size. Include the nearest count either way.
        cuts = np.unique(
            np.r_[
                np.where((n[:, 0] >= 0.5 * nref[0]) & (n[:, 0] <= 1.6 * nref[0]))[0],
                int(np.argmin(abs(n[:, 0] - nref[0]))),
            ]
        )
        cuts = cuts[(cuts >= 1) & (n[cuts, 2] > 0) & (n[cuts, 1] > 0)]
        if not len(cuts):
            continue
        cuts = cuts[np.r_[True, (np.diff(obs[cuts], axis=0) != 0).any(1)]]
        obs = obs[cuts]
        penalty = np.mean(np.abs(obs.reshape(-1, 3, 2) - ref[None]).sum(2) / nref, axis=1)
        for code in CODES:
            score = df[mode + "_" + code].values[jt]
            assert (score >= 0).all()
            arr = x[jt] * 11 + score
            hist = counts(np.bincount(arr, minlength=upper * 11).reshape(-1, 11))[cuts]
            total = counts(
                np.bincount(arr, weights=np.abs(r[jt]), minlength=upper * 11).reshape(-1, 11)
            )[cuts]
            assert np.array_equal(hist.sum(1), n[cuts, 2])
            yield mode, day, up, down, k, cuts, obs, penalty, code, hist, total


def grid(ds, extended):
    df = pd.read_parquet(H / "data" / f"{ds}_windows.parquet")
    if extended:
        df = add_adjustments(df)
    target = np.array(REF[ds]["bars"], float)
    has = np.isfinite(target)
    best = []
    tally = 0
    exact = 0
    joint_exact = 0
    checked = 0
    for mode, day, (up, down) in itertools.product(SCHEMES, ["D", "T"], GATES):
        for m, d, u, v, k, cuts, obs, cost, code, hist, total in series(
            df, ds, mode, day, up, down, MAXCUT if extended else FILT
        ):
            n = (hist @ WEIGHTS).reshape(len(cuts), -1, 5)
            val = (total @ WEIGHTS).reshape(n.shape) / np.maximum(1, n)
            dev = np.abs(val[:, :, has] / target[has] - 1)
            # A required empty bar costs a unit. Shrink support of tiny cells in the ranking only.
            barcost = (dev + 0.2 * np.maximum(0, 1 - n[:, :, has] / 5)).mean(2)
            joint = cost[:, None] + barcost
            exact += int((cost == 0).sum()) * len(CUTS)
            joint_exact += int(
                (
                    (cost[:, None] == 0)
                    & (np.abs(val[:, :, has] - target[has]) <= 0.00500001).all(2)
                ).sum()
            )
            tally += joint.size
            checked += len(cuts)
            # Keep optimal cut-points per rule. Ties prefer less change from Qwen.
            adj = np.abs(CUTS - CUTS[BASE]).sum(1)
            bestidx = np.argmin(joint + 1e-11 * adj[None], 1)
            for i, th in enumerate(cuts):
                for tag, z in [("raw", BASE), ("monotone", bestidx[i])]:
                    rec = dict(
                        dataset=ds,
                        day=d,
                        assignment=m,
                        condition=k,
                        min_count=int(th),
                        up=u,
                        down=v,
                        cap=code,
                        scoring=tag,
                        ends="-".join(map(str, CUTS[z])),
                        count_error=cost[i],
                        fig_error=barcost[i, z],
                        joint=joint[i, z],
                        represented=int((n[i, z, has] > 0).sum()),
                        required=int(has.sum()),
                        min_group=int(n[i, z, has].min()),
                        test_mean=total[i].sum() / hist[i].sum(),
                    )
                    rec.update(
                        zip(
                            [
                                "train_up",
                                "train_down",
                                "dev_up",
                                "dev_down",
                                "test_up",
                                "test_down",
                            ],
                            obs[i],
                        )
                    )
                    rec.update({"n" + str(j): int(n[i, z, j]) for j in range(5)})
                    rec.update(
                        {"abs" + str(j): val[i, z, j] if n[i, z, j] else np.nan for j in range(5)}
                    )
                    best.append(rec)
    table = pd.DataFrame(best)
    table["anchor"] = table.assignment.eq("next") & table.day.eq("D")
    table["no_return_filter"] = table.up.eq(0)
    table["all_news"] = table.cap.eq("q")
    table["joint_half"] = table.count_error + 0.5 * table.fig_error
    table["joint_double"] = table.count_error + 2 * table.fig_error
    table.sort_values(
        ["joint", "count_error", "fig_error", "day", "assignment", "cap", "ends"], inplace=True
    )
    table.to_csv(O / f"{ds}_profiles.csv.gz", index=False, float_format="%.9g")
    counts_summary = dict(
        dataset=ds,
        comparisons=tally,
        profiles=checked,
        maps=len(CUTS),
        exact_counts=exact,
        exact_both=joint_exact,
    )
    (O / f"{ds}_search.json").write_text(json.dumps(counts_summary, indent=2))

    def first(t, c="joint"):
        return t.iloc[t[c].argmin()]

    raw = table[table.scoring == "raw"]
    mono = table[table.scoring == "monotone"]
    a = mono[mono.anchor]
    result = {}
    for label, t, col in [
        ("count_only", raw, "count_error"),
        ("raw_joint", raw, "joint"),
        ("mapped_joint", mono, "joint"),
        ("mapped_half", mono, "joint_half"),
        ("mapped_double", mono, "joint_double"),
        ("aligned_joint", a, "joint"),
        ("aligned_no_gate", a[a.no_return_filter], "joint"),
        ("aligned_no_gate_raw", raw[raw.anchor & raw.no_return_filter], "joint"),
        ("all_titles", a[a.all_news], "joint"),
        ("table4_compatible_cap", a[a.cap != "first1"], "joint"),
        ("no_gate_keep5", a[a.no_return_filter & (a.cap != "first1")], "joint"),
        ("stable", mono[mono.min_group >= 5] if (mono.min_group >= 5).any() else mono, "joint"),
    ]:
        result[label] = first(t, col).to_dict()
    result = pd.DataFrame(result).T.rename_axis("profile").reset_index()
    top = mono[mono.joint <= mono.joint.min() + 0.05].copy()
    for j in range(5):
        top["share" + str(j)] = top["n" + str(j)] / (top.test_up + top.test_down)
    top.to_csv(O / f"{ds}_near.csv", index=False)
    print(ds, counts_summary, "near", len(top), flush=True)
    print(
        result[result.profile.isin(["raw_joint", "mapped_joint", "aligned_no_gate"])][
            [
                "profile",
                "assignment",
                "day",
                "condition",
                "min_count",
                "up",
                "cap",
                "ends",
                "joint",
                "represented",
                "required",
            ]
        ].to_string(index=False),
        flush=True,
    )
    return result


def main():
    a = pd.concat([grid(x, "--base" not in sys.argv) for x in DS], ignore_index=True)
    a.to_csv(O / "best.csv", index=False)


if __name__ == "__main__":
    main()
