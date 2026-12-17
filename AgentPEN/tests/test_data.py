import io
import json
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import matthews_corrcoef
from agentpen.data import NewsMemory, records, date_column, split_day
from agentpen.features import parse, pool, annotate, input_hash
from agentpen.run import metrics


def articles():
    f = pd.DataFrame(
        [
            ("a", "A", "2020-12-21", "old", 8, 14, "$A,B"),
            ("b", "B", "2020-12-30", "expired", 9, 0, "B"),
            ("c", "B", "2020-12-31", "today", 5, 1, "B"),
            ("d", "B", "2021-01-04", "future", 10, 3, "B"),
            ("e", "B", "2020-12-29", "weak", 4, 14, "B"),
            ("f", "A", "2020-12-31", "other", 10, 2, "A"),
        ],
        columns=["hid", "ticker", "date", "text", "relevance", "duration", "affected"],
    )
    f["company"] = f["ticker"]
    return f


def test_spatial_temporal_threshold_topk():
    df = articles()
    m = NewsMemory(df, ["A", "B"])
    t = date_column(df)[2]
    assert list(m.windows("B", [(t, None), (t + 4, None), (t + 5, None)], 10)) == [
        [0, 2],
        [3, 0],
        [3],
    ]
    assert list(m.windows("B", [(t, t - 4)], 10)) == [[2]]
    assert list(m.windows("B", [(t, None)], 1)) == [[0]]
    assert list(m.windows("A", [(t, None)], 10)) == [[5, 0]]


def test_no_future_in_features():
    dates = pd.bdate_range("2020-12-14", periods=30).strftime("%Y-%m-%d")
    c = np.arange(30) + 100.0
    p = pd.DataFrame(dict(ticker="B", date=dates, adjclose=c, high=c + 2, low=c - 1))
    a, stats = records(p, articles())
    assert stats["purged_boundaries"] == 1
    assert all(split_day(r.day, "CMIN") == split_day(r.next_day, "CMIN") for r in a)
    r = a[0]
    assert r.day == dates[5] and r.next_day == dates[6]
    np.testing.assert_allclose(r.price[:, 0], c[1:6] / c[:5] - 1, rtol=1e-6)
    p.loc[6, "adjclose"] = 10
    b, _ = records(p, articles())
    assert b[0].y != r.y and r.selected == b[0].selected
    assert np.array_equal(b[0].price, r.price)


def test_metrics():
    for p in ([0.0, 0.8, 0.2, 0.4], [0.0, 0.0, 0.0, 0.0]):
        y = [0, 1, 1, 0]
        assert metrics(y, p)["mcc"] == pytest.approx(matthews_corrcoef(y, np.asarray(p) > 0.5))


def test_annotation_and_pooling():
    p = parse('{"Correlation":5,"Duration":0,"Affected stocks":"$A,B"}', "A")
    assert p == dict(relevance=5, duration=0, affected="A,B")
    with pytest.raises(ValueError):
        parse('{"Correlation":5,"Duration":31,"Affected stocks":"A"}', "A")
    h = torch.tensor([[[0.0, 2.0], [2.0, 0.0], [100.0, 4.0]]])
    torch.testing.assert_close(
        pool(h, torch.tensor([[1, 1, 0]])), torch.tensor([[0.5**0.5, 0.5**0.5]])
    )


def test_mock_endpoint_resume_and_invalidation(tmp_path, monkeypatch):
    calls = []

    def respond(req, timeout):
        calls.append(req)
        return io.BytesIO(
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"Correlation":6,"Duration":4,"Affected stocks":"A,B"}'
                            }
                        }
                    ]
                }
            ).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", respond)
    df = articles()
    f = tmp_path / "annotations.jsonl"
    annotate(df, f, "http://localhost/mock", "test", 1)
    annotate(df, f, "http://localhost/mock", "test")
    assert len(calls) == len(df)
    assert json.loads(f.read_text().splitlines()[0])["input_sha256"] == input_hash(df.iloc[0])
    df.loc[0, "text"] = "edited"
    with pytest.raises(ValueError):
        annotate(df, f, "http://localhost/mock", "test")


def test_pairwise_routing_and_no_wrong_score():
    df = articles()
    m = NewsMemory(df, ["A", "B"], target_scored=True)
    t = date_column(df)[2]
    # Cross-listed article (row 0) about A has no B-specific score.
    assert list(m.windows("B", [(t, None)], 10)) == [[2]]
    assert list(m.windows("A", [(t, None)], 10)) == [[5, 0]]


def test_normalized_prices_and_sample_index(tmp_path):
    from agentpen.data import filter_manifest

    dates = pd.bdate_range("2015-01-05", periods=9).strftime("%Y-%m-%d")
    p = pd.DataFrame(
        dict(
            ticker="A",
            date=dates,
            movement=[-0.1, 0.2, 0.1, 0, -0.3, 0, 0.2, 0.3, -0.4],
            high_rel=0.011,
            low_rel=-0.012,
        )
    )
    rows, _ = records(p, articles(), market="AgentPEN-US")
    assert len(rows) == 4 and [r.y for r in rows] == [0, 1, 1, 0]
    np.testing.assert_allclose(rows[0].price[:, 0], p.movement[:5])
    f = tmp_path / "ids.csv"
    header = "ticker,as_of,forecast_date,split,y\n"
    line = f"A,{dates[4]},{dates[5]},train,0\n"
    f.write_text(header + line)
    assert filter_manifest(rows, f) == [rows[0]]
    for invalid in (line + line, line.replace("train", "val"), line.replace(",0", ",1")):
        f.write_text(header + invalid)
        with pytest.raises(ValueError):
            filter_manifest(rows, f)


def test_publication_after_file_date_and_after_close():
    from datetime import date
    from tools.agentpen_us import available_day

    pub, day = available_day("Thu, 22 Aug 2024 02:21:00 GMT", date(2014, 2, 22))
    assert pub == date(2024, 8, 21) and day == date(2024, 8, 22)
    assert available_day("Tue, 31 Dec 2013 08:00:00 GMT", date(2014, 1, 1))[1] == date(2014, 1, 1)


def test_annotation_to_training_table_and_stale_text(tmp_path):
    from agentpen.data import read_news

    h = articles()[["hid", "ticker", "date", "text", "company"]].copy()
    h.to_parquet(tmp_path / "headlines.parquet", index=False)
    q = tmp_path / "ann.jsonl"
    q.write_text(
        "".join(
            json.dumps(
                dict(
                    hid=r.hid, relevance=8, duration=15, affected="A,B", input_sha256=input_hash(r)
                )
            )
            + "\n"
            for r in h.itertuples()
        )
    )
    assert len(read_news(tmp_path, q)) == len(h)
    h.loc[0, "text"] = "different"
    h.to_parquet(tmp_path / "headlines.parquet", index=False)
    with pytest.raises(ValueError, match="Stale"):
        read_news(tmp_path, q)


def test_cache_and_future_prices_do_not_change_inputs(tmp_path):
    from tools.demo import fixture
    from agentpen.data import Market, Windows
    from agentpen.run import signature

    fixture(tmp_path)
    m = Market(tmp_path)
    hashes = signature(tmp_path, None)
    r = m.parts["val"][0]
    samples = Windows(m, "val")
    f = tmp_path / "prices.parquet"
    prices = pd.read_parquet(f)
    prices.loc[(prices.ticker == r.ticker) & (prices.date == r.next_day), "adjclose"] = (
        1 if r.y else 500
    )
    prices.to_parquet(f, index=False)
    assert signature(tmp_path, None) != hashes
    altered = Windows(Market(tmp_path), "val")
    assert samples[0][3] != altered[0][3]
    for before, after in zip(samples[0][:3], altered[0][:3]):
        np.testing.assert_array_equal(before, after)
