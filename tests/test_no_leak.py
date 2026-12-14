"""Scheme-required positive checks plus injected leakage rejection."""
import copy
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from data.build_dataset import build_samples, check_no_leak


def test_constructed_samples_have_no_future_news(price_frame, headline_frame):
    rows, audits, _ = build_samples(headline_frame, price_frame, "US")
    check_no_leak(pd.DataFrame(rows), headline_frame, audits)


def test_future_news_injection_is_detected(price_frame, headline_frame):
    rows, _, _ = build_samples(headline_frame, price_frame, "US")
    row = copy.deepcopy(rows[0])
    row["hids"][0] = headline_frame.iloc[-1].hid
    with pytest.raises(AssertionError, match="Future"):
        check_no_leak(pd.DataFrame([row]), headline_frame)


def test_wrong_day_alignment_is_detected(price_frame, headline_frame):
    rows, audits, _ = build_samples(headline_frame, price_frame, "US")
    audits[0]["headline_mapped_dates"][0] = "2099-01-01"
    with pytest.raises(AssertionError):
        check_no_leak(pd.DataFrame(rows), headline_frame, audits)


def test_wrong_stock_and_unknown_hid_rejected(price_frame, headline_frame):
    rows, _, _ = build_samples(headline_frame, price_frame, "US")
    wrong = copy.deepcopy(rows[0])
    wrong["ticker"] = "MSFT"
    with pytest.raises(AssertionError, match="Cross-stock"):
        check_no_leak(pd.DataFrame([wrong]), headline_frame)
    wrong["hids"][0] = "US_missing"
    with pytest.raises(AssertionError, match="Unknown"):
        check_no_leak(pd.DataFrame([wrong]), headline_frame)


@pytest.mark.parametrize("market", ["US", "CN"])
def test_real_artifact_no_leak_when_available(market):
    root = Path(os.environ.get("AGENTPEN_ARTIFACT_ROOT", Path(__file__).resolve().parents[1] / "artifacts")) / market
    sample_files = [root / name for name in ("samples_tmp.parquet", "samples.parquet", "samples_b3.parquet", "samples_b5.parquet") if (root / name).exists()]
    if not sample_files:
        pytest.skip(f"Real CMIN-{market} artifacts not available; synthetic checks are not a substitute")
    headlines = pd.read_parquet(root / "headlines.parquet")
    for path in sample_files:
        audit_path = path.with_name(path.stem + "_audit.jsonl")
        assert audit_path.exists(), "Require date provenance, not only max-news-date check"
        audits = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
        check_no_leak(pd.read_parquet(path), headlines, audits)
