import pandas as pd
import pytest
import io
import json
import tarfile

from data.build_dataset import clean_headlines, load_prices
from scripts.resolve_cn_tickers import match_sequences


def test_cn_local_archive_and_directory_give_identical_ids_and_text(tmp_path):
    path = tmp_path / "news/preprocessed/公司甲/2020-01-02"
    path.parent.mkdir(parents=True)
    content = json.dumps({"text": ["公", "司", " ", "发", "布", "年", "报"]}, ensure_ascii=False) + "\n"
    path.write_text(content, encoding="utf-8")
    archive = tmp_path / "news.tar"
    with tarfile.open(archive, "w") as handle:
        raw = content.encode("utf-8")
        info = tarfile.TarInfo("CMIN-CN/news/preprocessed/公司甲/2020-01-02")
        info.size = len(raw)
        handle.addfile(info, io.BytesIO(raw))
    expected, expected_stats = clean_headlines(tmp_path, "CN")
    actual, actual_stats = clean_headlines(tmp_path, "CN", cn_news_archive=archive)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual_stats == expected_stats


def test_mapping_requires_unique_complete_positive_sequence():
    raw = {"000001.sz": {"2020-01-02": 123, "2020-01-03": 456},
           "000002.sz": {"2020-01-02": 123, "2020-01-03": 789}}
    named = {"公司甲": {"2020-01-02": 123, "2020-01-03": 456}}
    mapping, _ = match_sequences(raw, named, minimum=2)
    assert mapping == {"000001.sz": "公司甲"}
    with pytest.raises(ValueError):
        match_sequences(raw, {"公司甲": {"2020-01-02": 123}}, minimum=1)
    with pytest.raises(ValueError):
        match_sequences(raw, {"公司甲": {"2020-01-02": 123, "2020-01-03": 999}}, minimum=1)
    with pytest.raises(ValueError):
        match_sequences(raw, named, minimum=3)


def test_explicit_exclusions_and_case_aliases(tmp_path):
    news = tmp_path / "news/raw"
    news.mkdir(parents=True)
    for ticker in ["C", "SNAP"]:
        pd.DataFrame([{"date": "2020-01-02", "ticker": ticker,
                       "name": "Snap Inc." if ticker == "SNAP" else "Citigroup Inc.",
                       "title": "Company releases detailed quarterly update"}]).to_csv(news / f"{ticker}.csv", sep="\t", index=False)
    headlines, stats = clean_headlines(tmp_path, "US", {"C"})
    assert headlines.ticker.tolist() == ["SNAP"] and stats["excluded_ticker_rows"] == 1
    raw = tmp_path / "price/raw"
    raw.mkdir(parents=True)
    for stem in ["C-PJ", "snap"]:
        pd.DataFrame({"Date": ["2020-01-02", "2020-01-03"], "High": [11, 12],
                      "Low": [9, 10], "Close": [10, 11], "Adj Close": [10, 11]}).to_csv(raw / f"{stem}.csv", index=False)
    prices, _ = load_prices(tmp_path, "US", {"snap": "SNAP"}, {"C-PJ"})
    assert set(prices.ticker) == {"SNAP"}
