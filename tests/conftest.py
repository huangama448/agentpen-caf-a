from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def price_frame():
    dates = pd.bdate_range("2020-12-01", periods=30).strftime("%Y-%m-%d").tolist()
    return pd.DataFrame({"ticker": "AAPL", "date": dates,
                         "prev_date": [None] + dates[:-1], "next_date": dates[1:] + [None],
                         "close": 100.0, "high": 110.0, "low": 90.0, "adjclose": 100.0,
                         "next_adjclose": 101.0, "p_close": [np.nan] + [0.01] * 29,
                         "p_high": [np.nan] + [0.02] * 29, "p_low": [np.nan] + [-0.01] * 29,
                         "y": [i % 2 for i in range(29)] + [-1], "valid_raw": True})


@pytest.fixture
def headline_frame(price_frame):
    rows = []
    for index, date in enumerate(price_frame.date):
        split = "train" if date <= "2020-12-31" else "val"
        rows.append({"hid": f"US_{index+1:06d}", "ticker": "AAPL", "date": date,
                     "text": f"Company reports quarterly results number {index}", "split": split, "company": "Apple Inc."})
    return pd.DataFrame(rows)
