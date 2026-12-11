from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from data.build_dataset import (HEADLINE_SCHEMA, SAMPLE_SCHEMA, build_samples,
                                clean_headlines, load_prices, save_samples,
                                split_for_date, validate_p0)


def test_us_title_only_tab_csv_exact_dedup_and_length(tmp_path):
    raw = tmp_path / "news/raw"
    raw.mkdir(parents=True)
    pd.DataFrame([
        {"date": "2020-12-01", "ticker": "AAPL", "title": "Apple reports strong quarterly earnings", "summary": "DO NOT READ"},
        {"date": "2020-12-01", "ticker": "AAPL", "title": "Apple reports strong quarterly earnings", "summary": "different"},
        {"date": "2020-12-01", "ticker": "AAPL", "title": "Too short", "summary": "Long misleading summary must never be used"},
        {"date": "2022-01-01", "ticker": "AAPL", "title": "Outside our specified experimental period"},
    ]).to_csv(raw / "AAPL.csv", sep="\t", index=False)
    source = pd.read_csv(raw / "AAPL.csv", sep="\t")
    source["name"] = "Apple Inc."
    source.to_csv(raw / "AAPL.csv", sep="\t", index=False)
    frame, stats = clean_headlines(tmp_path, "US")
    assert len(frame) == 1 and frame.iloc[0].text == "Apple reports strong quarterly earnings"
    assert stats["raw_rows"] == 4 and stats["duplicate"] == 1 and stats["too_short"] == 1
    assert frame.hid.tolist() == ["US_000001"]
    assert list(frame) == HEADLINE_SCHEMA.names
    assert frame.company.tolist() == ["Apple Inc."]


def test_cn_uses_filename_and_preserves_explicit_space(tmp_path):
    raw = tmp_path / "news/preprocessed/贵州茅台"
    raw.mkdir(parents=True)
    (raw / "2020-12-01").write_text(json.dumps({"text": ["公", "司", " ", "发", "布", "年", "报"],
                                                "created_at": "2099-01-01 01:00:00"}, ensure_ascii=False), encoding="utf-8")
    frame, _ = clean_headlines(tmp_path, "CN")
    assert frame.iloc[0].text == "公司 发布年报"
    assert frame.iloc[0].date == "2020-12-01"
    assert frame.iloc[0].ticker == "贵州茅台"
    assert frame.iloc[0].company == "贵州茅台"


def test_price_adjustment_hand_calculated_and_next_label(tmp_path):
    raw = tmp_path / "price/raw"
    raw.mkdir(parents=True)
    pd.DataFrame({"Date": ["2020-12-01", "2020-12-02", "2020-12-03"],
                  "Close": [100, 55, 55], "High": [110, 60, 60], "Low": [90, 50, 50],
                  "Adj Close": [50, 55, 55]}).to_csv(raw / "AAPL.csv", index=False)
    frame, _ = load_prices(tmp_path, "US")
    # Corporate split: raw 100->55, adjusted 50->55, actual +10%, not -45%.
    np.testing.assert_allclose(frame.iloc[1][["p_close", "p_high", "p_low"]].to_numpy(float), [0.1, 0.2, 0.0])
    assert frame.y.tolist() == [1, 0, -1]  # unchanged close belongs to class 0
    assert np.isnan(frame.iloc[0].p_close)


def test_cn_close_fallback_is_logged_and_us_rejects(tmp_path):
    raw = tmp_path / "price/raw"
    raw.mkdir(parents=True)
    pd.DataFrame({"Date": ["2020-12-01", "2020-12-02"], "High": [11, 12],
                  "Low": [9, 10], "Close": [10, 11]}).to_csv(raw / "贵州茅台.csv", index=False)
    _, stats = load_prices(tmp_path, "CN")
    assert stats["cn_close_fallback_tickers"] == ["贵州茅台"]
    with pytest.raises(ValueError, match="requires Adj Close"):
        load_prices(tmp_path, "US")


def test_invalid_price_day_not_dropped_or_bridged(tmp_path):
    raw = tmp_path / "price/raw"
    raw.mkdir(parents=True)
    pd.DataFrame({"Date": ["2020-12-01", "2020-12-02", "2020-12-03"],
                  "High": [11, "bad", 12], "Low": [9, 9, 10], "Close": [10, 10, 11],
                  "Adj Close": [10, 10, 11]}).to_csv(raw / "AAPL.csv", index=False)
    frame, stats = load_prices(tmp_path, "US")
    assert len(frame) == 3 and stats["invalid_raw_rows"] == 1
    assert np.isnan(frame.iloc[2].p_close) and frame.iloc[0].y == -1


def test_weekend_maps_to_next_trading_day(price_frame, headline_frame):
    headlines = headline_frame.iloc[:0].copy()
    headlines.loc[0] = {"hid": "US_999999", "ticker": "AAPL", "date": "2020-12-06",
                        "text": "Sunday news before next trading day", "split": "train", "company": "Apple Inc."}
    rows, audits, _ = build_samples(headlines, price_frame, "US")
    assert rows and rows[0]["T"] == "2020-12-08"
    assert rows[0]["day_idx"][0] == 3  # window Dec2,3,4,7,8
    assert audits[0]["headline_mapped_dates"] == ["2020-12-07"]


def test_top10_and_fixed_cohort_b3_b5(price_frame):
    date = price_frame.iloc[5].date
    headlines = pd.DataFrame([{"hid": f"US_{i:06d}", "ticker": "AAPL", "date": date,
                               "text": f"Company detailed news event {i}", "split": "train"} for i in range(12)])
    scores = pd.DataFrame({"hid": headlines.hid, "relevance": [10] * 10 + [5, 5]})
    rows, _, _ = build_samples(headlines, price_frame, "US", "formal", scores)
    cohort = pd.DataFrame(rows)
    assert rows[0]["hids"] == headlines.hid[:10].tolist()
    p0 = pd.DataFrame({"hid": headlines.hid, "p0_up": [0.3] * 10 + [0.9, 0.9],
                       "p0_down": [0.3] * 10 + [0.05, 0.05], "p0_unc": [0.4] * 10 + [0.05, 0.05]})
    b5, _, _ = build_samples(headlines, price_frame, "US", "B5", scores, p0, cohort)
    assert len(b5) == len(rows) and all(sum(s["mask"]) == 0 for s in b5)
    b3, _, _ = build_samples(headlines, price_frame, "US", "B3", cohort=cohort)
    assert [r["sid"] for r in b3] == [r["sid"] for r in rows]


def test_formal_rejects_missing_or_duplicate_scores(price_frame, headline_frame):
    with pytest.raises(ValueError, match="require B"):
        build_samples(headline_frame, price_frame, "US", "formal")
    scores = pd.DataFrame({"hid": headline_frame.hid[:-1], "relevance": 8})
    with pytest.raises(ValueError, match="Missing/invalid"):
        build_samples(headline_frame, price_frame, "US", "formal", scores)
    scores = pd.DataFrame({"hid": [headline_frame.iloc[0].hid] * 2, "relevance": 8})
    with pytest.raises(ValueError, match="Duplicate"):
        build_samples(headline_frame, price_frame, "US", "formal", scores)


def test_p0_rejects_missing_probabilities(headline_frame):
    bad = pd.DataFrame({"hid": headline_frame.hid, "p0_up": 0.8, "p0_down": 0.8, "p0_unc": 0.8})
    with pytest.raises(ValueError, match="normalized"):
        validate_p0(headline_frame, bad)


def test_parquet_schema_roundtrip_including_empty(tmp_path, price_frame, headline_frame):
    rows, audit, _ = build_samples(headline_frame, price_frame, "US")
    save_samples(tmp_path, "samples.parquet", rows, audit)
    frame = pd.read_parquet(tmp_path / "samples.parquet")
    assert len(frame.iloc[0]["price_feat"]) == 15 and len(frame.iloc[0]["mask"]) == 10
    save_samples(tmp_path, "empty.parquet", [], [])
    assert list(pd.read_parquet(tmp_path / "empty.parquet")) == SAMPLE_SCHEMA.names


def test_scheme_split_boundaries():
    assert split_for_date("2020-12-31") == "train"
    assert split_for_date("2021-01-01") == "val"
    assert split_for_date("2021-05-31") == "val"
    assert split_for_date("2021-06-01") == "test"
    assert split_for_date("2022-01-01") is None


def test_missing_stock_trading_day_is_not_bridged(price_frame, headline_frame):
    # A second stock establishes that the absent date was a market trading day.
    calendar_stock = price_frame.copy()
    calendar_stock["ticker"] = "CALENDAR_ONLY"
    broken = price_frame.drop(index=7).copy()
    dates = broken.date.tolist()
    # Emulate features computed from the broken file's previous observed row.
    broken["prev_date"] = [None] + dates[:-1]
    broken["next_date"] = dates[1:] + [None]
    prices = pd.concat([broken, calendar_stock], ignore_index=True)
    rows, audit, stats = build_samples(headline_frame, prices, "US")
    assert stats["excluded"]["missing_market_trading_day"] > 0
    market_dates = price_frame.date.tolist()
    for row, record in zip(rows, audit):
        position = market_dates.index(row["T"])
        assert record["price_dates"] == market_dates[position - 4:position + 1]
        assert record["first_feature_prev_date"] == market_dates[position - 5]
        assert record["label_next_date"] == market_dates[position + 1]
