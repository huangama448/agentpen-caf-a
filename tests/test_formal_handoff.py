"""Corruption checks for real cross-member data transfers; fixtures are synthetic."""
from __future__ import annotations

import copy
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.build_dataset import (HEADLINE_SCHEMA, build_samples, check_no_leak,
                                check_paired_cohort, validate_p0, validate_relevance)
from scripts.finalize_a_samples import CODE_FILES, ROOT, finalize, readiness, verify_market


@pytest.mark.parametrize("kind", ["relevance", "p0"])
def test_rejects_mixed_market_handoff(headline_frame, kind):
    if kind == "relevance":
        table = pd.DataFrame({"hid": headline_frame.hid, "relevance": 8})
        table.loc[len(table)] = ["CN_foreign", 8]
        check = validate_relevance
    else:
        table = pd.DataFrame({"hid": headline_frame.hid, "p0_up": 0.8, "p0_down": 0.1, "p0_unc": 0.1})
        table.loc[len(table)] = ["CN_foreign", 0.8, 0.1, 0.1]
        check = validate_p0
    with pytest.raises(ValueError, match="foreign hid"):
        check(headline_frame, table)


def test_cohort_corruption_cannot_pass_by_matching_keys(price_frame, headline_frame):
    scores = pd.DataFrame({"hid": headline_frame.hid, "relevance": 8})
    rows, _, _ = build_samples(headline_frame, price_frame, "US", "formal", scores)
    changed = pd.DataFrame(copy.deepcopy(rows))
    changed.loc[0, "y"] = 1 - changed.loc[0, "y"]
    with pytest.raises(ValueError, match="label differs"):
        build_samples(headline_frame, price_frame, "US", "B3", cohort=changed)
    changed = pd.DataFrame(copy.deepcopy(rows))
    changed.loc[0, "price_feat"][0] += 0.2
    with pytest.raises(ValueError, match="price features differ"):
        check_paired_cohort(pd.DataFrame(rows), changed)


def test_audit_duplicate_and_padding_day_rejected(price_frame, headline_frame):
    rows, audits, _ = build_samples(headline_frame, price_frame, "US")
    with pytest.raises(AssertionError, match="Duplicate audit"):
        check_no_leak(pd.DataFrame(rows), headline_frame, audits + [audits[0]])
    changed = copy.deepcopy(rows)
    changed[0]["hids"][-1] = ""
    changed[0]["mask"][-1] = 0
    changed[0]["day_idx"][-1] = 2
    with pytest.raises(AssertionError, match="day_idx=0"):
        check_no_leak(pd.DataFrame(changed), headline_frame)


def test_formal_build_package_resume_and_tamper_detection(tmp_path):
    dates = pd.bdate_range("2020-12-01", "2021-06-15").strftime("%Y-%m-%d").tolist()
    for market in ("US", "CN"):
        out = tmp_path / "artifacts" / market
        out.mkdir(parents=True)
        prices = pd.DataFrame({"ticker": "AAPL", "date": dates,
                               "prev_date": [None] + dates[:-1], "next_date": dates[1:] + [None],
                               "p_close": [np.nan] + [0.01] * (len(dates) - 1), "p_high": 0.02, "p_low": -0.01,
                               "y": [i % 2 for i in range(len(dates) - 1)] + [-1]})
        prices.to_parquet(out / "prices.parquet", index=False)
        headlines = pd.DataFrame([{"hid": f"{market}_{i:06d}", "ticker": "AAPL", "date": date,
                                    "text": "Company quarterly business update", "split": "train" if date <= "2020-12-31" else "val" if date <= "2021-05-31" else "test",
                                    "company": "Apple Inc." if market == "US" else "AAPL"}
                                   for i, date in enumerate(dates, 1)], columns=HEADLINE_SCHEMA.names)
        headlines.to_parquet(out / "headlines.parquet", index=False)
        (tmp_path / "complexity").mkdir(exist_ok=True)
        pd.DataFrame({"hid": headlines.hid, "relevance": [8 if i % 3 else 2 for i in range(len(headlines))]}).to_parquet(
            tmp_path / "complexity" / f"{market}_relevance.parquet", index=False)
        pd.DataFrame({"hid": headlines.hid, "p0_up": 0.3, "p0_down": 0.3, "p0_unc": 0.4}).to_parquet(
            tmp_path / "complexity" / f"{market}_p0.parquet", index=False)
    for name in CODE_FILES:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    assert readiness(tmp_path)["markets"]["US"]["ready_for_formal_samples"]
    assert not readiness(tmp_path)["caf_code_present"]
    report = finalize(tmp_path, build=True, package=True)
    assert len(report["outputs"]) == 12
    assert report["generation"]["git"]["head"] is None  # never invent a commit
    for market in ("US", "CN"):
        views = report["markets"][market]["views"]
        assert views["samples_b5.parquet"]["all_news_filtered_rows"] == views["samples.parquet"]["rows"]
        assert views["samples_b3.parquet"]["rows"] == views["samples.parquet"]["rows"]
        with zipfile.ZipFile(tmp_path / "deliverables" / f"A_formal_{market}.zip") as archive:
            assert archive.testzip() is None
            manifest = json.loads(archive.read("logs/a_formal_manifest.json"))
            assert manifest["outputs"] == report["outputs"]
            assert not any(name.endswith("gte.npy") for name in archive.namelist())
    # Safe resume uses identical generation source and recorded output hashes.
    resumed = finalize(tmp_path, build=True, package=False)
    assert resumed["generation"] == report["generation"]
    path = tmp_path / "artifacts/US/samples_b3.parquet"
    changed = pd.read_parquet(path)
    changed.loc[0, "y"] = 1 - changed.loc[0, "y"]
    import pyarrow as pa
    from data.build_dataset import SAMPLE_SCHEMA
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pandas(changed, schema=SAMPLE_SCHEMA, preserve_index=False), path)
    with pytest.raises(ValueError, match="label differs"):
        verify_market(tmp_path, "US")
    with pytest.raises(ValueError, match="Completed output changed"):
        finalize(tmp_path, build=True, package=False)


def test_readiness_and_build_fail_closed_without_b_files(tmp_path):
    assert not readiness(tmp_path)["markets"]["US"]["ready_for_formal_samples"]
    with pytest.raises(FileNotFoundError, match="Manual B-v2 transfer"):
        finalize(tmp_path, build=True, package=True)
