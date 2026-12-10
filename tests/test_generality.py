import json

import numpy as np
import pandas as pd
import pytest

from data.build_dataset import build_samples, save_samples
from data.loader import StockDataset
from eval.train_a import load_caf_factory
from scripts.compare_generality_a import align, compare, majority_vote


def test_missing_caf_does_not_silently_run_backbone():
    with pytest.raises(RuntimeError, match="waiting for C"):
        load_caf_factory("models.nonexistent_caf:build_model")


def test_paired_comparison_requires_same_cohort_and_labels():
    base = pd.DataFrame({"sid": ["s1", "s2"], "ticker": "AAPL", "T": "2021-06-01",
                         "y": [0, 1], "prediction": [0, 0]})
    with pytest.raises(ValueError, match="cohorts differ"):
        align(base, base.iloc[:1])
    wrong = base.copy()
    wrong.loc[0, "y"] = 1
    with pytest.raises(ValueError, match="y differs"):
        align(base, wrong)
    wrong = base.copy()
    wrong.loc[0, "prediction"] = 2
    with pytest.raises(ValueError, match="binary"):
        align(base, wrong)


def test_paired_bootstrap_and_mcnemar_known_direction():
    labels = [0, 1] * 30
    base = pd.DataFrame({"sid": [f"s{i}" for i in range(60)], "ticker": "AAPL", "T": "2021-06-01",
                         "y": labels, "prediction": [1 - y for y in labels]})
    caf = base.copy()
    caf["prediction"] = labels
    report = compare(base, caf)
    assert report["mcc_delta"] == 2 and report["bootstrap_ci95"] == [2.0, 2.0]
    assert report["bootstrap_one_sided_p"] < .01
    assert report["mcnemar_exact_two_sided_p"] < .01


def test_generality_loader_uses_all_b3_titles_even_low_relevance(tmp_path, price_frame, headline_frame):
    headlines = headline_frame.loc[headline_frame.date <= "2020-12-31"].copy()
    scores = pd.DataFrame({"hid": headlines.hid, "relevance": [8] + [1] * (len(headlines) - 1)})
    # Use temporary cohort to include windows, then B3 selects without relevance filtering.
    rows, audit, _ = build_samples(headlines, price_frame, "US")
    b3, audit, _ = build_samples(headlines, price_frame, "US", "B3", cohort=pd.DataFrame(rows))
    headlines.to_parquet(tmp_path / "headlines.parquet", index=False)
    save_samples(tmp_path, "samples_b3.parquet", b3, audit)
    (tmp_path / "emb").mkdir()
    np.save(tmp_path / "emb/gte.npy", np.zeros((len(headlines), 1024), np.float32))
    (tmp_path / "emb/hid_index.json").write_text(json.dumps({h: i for i, h in enumerate(headlines.hid)}))
    complexity = scores.copy()
    for column in ("s_hat_P", "s_hat_Q", "d_hat"):
        complexity[column] = .2
    complexity["p0_up"], complexity["p0_down"], complexity["p0_unc"] = .6, .2, .2
    complexity["called"] = 0
    for column in ("q1_up", "q1_down", "q1_unc"):
        complexity[column] = np.nan  # uncalled Q1 is not used
    complexity["source"] = "probe"
    complexity.to_parquet(tmp_path / "complexity.parquet", index=False)
    dataset = StockDataset(tmp_path, "train", "samples_b3.parquet", use_complexity=True)
    item = dataset[0]
    assert item["complexity"].shape == (10, 4) and item["direction"].shape == (10, 3)
    assert (item["complexity"][item["mask"], 3] < .5).any()
    np.testing.assert_allclose(item["direction"][item["mask"]].numpy(), np.tile([.6, .2, .2], (int(item["mask"].sum()), 1)))
    assert item["called"].sum() == 0
