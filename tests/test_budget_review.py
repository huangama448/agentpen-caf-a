"""Small constructed examples, independent of network and v2 input files."""

import numpy as np
import pandas as pd
import pytest

from scripts.b_explore import budget_inputs as src
from scripts.b_explore import budget_review as br


def examples():
    return pd.DataFrame(
        dict(
            probe=[0.8, 0.8, 0.5, 0.3],
            confidence=[0.1, 0.2, 0.6, 0.9],
            flip=[1, 0, 1, 0],
            highD=[1, 1, 0, 0],
            tok=[4, 3, 2, 1],
        ),
        index=list("abcd"),
    )


def test_equal_quota_ties_and_expectation():
    x = examples()
    chosen = []
    rows = {r["method"]: r for r in br.assess(x, "US", "v2", chosen, pcts=[5])}
    assert [br.quota(n, 5) for n in [2282, 2298, 7934, 7993]] == [115, 115, 397, 400]
    assert {r["k"] for r in rows.values()} == {1}
    assert [entry[-1] for entry in chosen] == ["d", "a"]
    assert rows["probe"]["recall_flip"] == 0.5
    assert rows["probe"]["agree_with_Q"] == 0.75
    assert rows["confidence"]["token_per_flip_est"] is None
    assert rows["random"]["hits_flip"] == 0.5
    assert rows["random"]["token_est"] == 2.5
    assert rows["random"]["token_per_flip_est"] == 5
    assert [r["token_est"] for r in br.endpoints(x, "US")] == [0, 10]


def test_resampled_top_k_is_reranked_and_can_repeat():
    x = examples()
    orders = [br.rank(x, a) for a in ("probe", "confidence")]
    y = x.flip.to_numpy()
    for draw in ([1, 1, 2, 3], [0, 0, 0, 3], [0, 2, 2, 3], [2, 2, 3, 3], [1, 1, 3, 3]):
        weights = np.bincount(draw, minlength=len(x))
        got = br.bootstrap_delta(y, orders, weights, 2)
        sample = x.iloc[draw]
        hits = [
            sample.sort_values(col, ascending=False, kind="stable").head(2).flip.sum()
            for col in ("probe", "confidence")
        ]
        if sample.flip.sum():
            assert got == pytest.approx((hits[0] - hits[1]) / sample.flip.sum())
        else:
            assert np.isnan(got)


def test_bootstrap_repeats_with_same_seed():
    result = br.paired(examples(), "US", "probe", 50)
    assert result == br.paired(examples(), "US", "probe", 50)
    assert result["delta_recall"] == 0.5 and 0 < result["valid"] <= 50


def test_no_invented_calls_or_lengths(tmp_path):
    raw = pd.DataFrame({"hid": ["US_0", "US_1"], "called": [0, 1]})
    path = tmp_path / "US_calls.csv.gz"
    br.save(src.call_table(raw, "US"), path)
    df = pd.read_csv(path)
    assert df.hid.tolist() == raw.hid.tolist()
    assert df.source_version.eq("b-complexity-v2").all()
    assert pd.isna(df.selected[0]) and df.selected[1] == 1
    assert df[["truncated", "token_count"]].isna().all().all()


def test_fail_closed_on_duplicate_or_wrong_market():
    for ids in [["US_1", "US_1"], ["CN_1", "US_2"]]:
        with pytest.raises(ValueError):
            src.indexed(pd.DataFrame({"hid": ids}), "US")
    with pytest.raises(ValueError):
        br.rank(examples().iloc[::-1], "probe")


def test_corrupt_cache_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(src, "CACHE", tmp_path)
    (tmp_path / "B_handoff_US.zip").write_bytes(b"bad file")
    with pytest.raises(ValueError, match="SHA-256"):
        src.package("US")
