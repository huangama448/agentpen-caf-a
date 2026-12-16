"""Read back the B delivery, independently checking identities and rankings."""

from pathlib import Path
import sys
import math

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.b_explore import budget_inputs as src


def verify(root):
    calls, main, cost = [root / d for d in ("b_calls_v1", "b_u1_v1", "b_cost_v1")]
    same = pd.read_csv(calls / "actual_call_totals.csv")
    assert_frame_equal(same, pd.read_csv(cost / "actual_call_totals.csv"))
    table = pd.read_csv(main / "budget.csv")
    spend = pd.read_csv(cost / "budget.csv")
    intervals = pd.read_csv(main / "paired_5pct.csv")
    keys = ["market", "score_family", "budget_pct", "method"]
    src.require((len(table), len(spend), len(intervals)) == (180, 144, 4), "Unexpected row counts")
    src.require(not table.duplicated(keys).any(), "Duplicate cells")
    assert_frame_equal(table[table.score_family != "v2"].reset_index(drop=True), spend[table.columns])
    selected = pd.read_csv(main / "simulated_selections.csv.gz")
    assert_frame_equal(
        selected[selected.score_family != "v2"].reset_index(drop=True),
        pd.read_csv(cost / "simulated_selections.csv.gz"),
    )
    groups = {k: g for k, g in selected.groupby(keys)}
    src.require(len(groups) == 144 and len(selected) == 68380, "Unexpected selection count")
    for m in src.SIZES:
        # Read with the same fields required by the C coverage analysis.
        raw, totals = src.actual(m)
        handoff = pd.read_csv(calls / (m + "_calls.csv.gz"))
        assert_frame_equal(raw, handoff[["hid", "called"]])
        src.require(
            handoff.market.eq(m).all() and handoff.source_version.eq(src.RELEASE).all(), "Bad version"
        )
        src.require(
            handoff.loc[handoff.called == 0, "selected"].isna().all()
            and handoff.loc[handoff.called == 1, "selected"].eq(1).all(),
            "Bad selection state",
        )
        src.require(
            handoff[["truncated", "token_count"]].isna().all().all(), "Unobserved fields must be empty"
        )
        assert_frame_equal(pd.DataFrame([totals]), same[same.market == m].reset_index(drop=True))
        del raw, handoff
        primary = src.cohort(m)
        repeat = src.cohort(m, True)
        for r in table[table.market == m].itertuples():
            data = repeat if r.score_family == "v2" else primary
            src.require(r.n == len(data) and r.k == math.ceil(r.n * r.budget_pct / 100), "Incorrect k")
            if r.method == "random":
                src.require(
                    np.isclose(r.recall_flip, r.k / r.n) and np.isclose(r.recall_highD, r.k / r.n),
                    "Random expectation",
                )
                continue
            key = (m, r.score_family, r.budget_pct, r.method)
            picks = groups.pop(key)
            gold = data.reset_index().sort_values([r.method, "hid"], ascending=[False, True]).head(r.k)
            src.require(
                picks["rank"].tolist() == list(range(1, r.k + 1))
                and picks.hid.tolist() == gold.hid.tolist(),
                "Incorrect IDs or order",
            )
            src.require(
                r.hits_flip == gold.flip.sum() and r.hits_highD == gold.highD.sum(), "Incorrect hits"
            )
            src.require(np.isclose(r.recall_flip, r.hits_flip / data.flip.sum()), "Incorrect coverage")
        for r in intervals[intervals.market == m].itertuples():
            g = table[
                (table.market == m) & (table.score_family == r.score_family) & (table.budget_pct == 5)
            ].set_index("method")
            delta = g.loc[r.method, "recall_flip"] - g.loc[r.base, "recall_flip"]
            src.require(
                np.isclose(delta, r.delta_recall) and r.valid == r.reps == 2000 and r.lo <= r.hi,
                "Bootstrap mismatch",
            )
        print(m, "all call rows, quotas, ranked IDs and 5% differences verified")
    src.require(not groups, "Unused simulated groups")
    print(
        "PASS: 180 budget rows, 144 cost rows, 68380 selections, 4 paired intervals, 2010840 call-table rows"
    )


if __name__ == "__main__":
    verify(src.ROOT / "bc_results")
