"""C's v1.1 contracts; validation never repairs or invents missing B signals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype, is_bool_dtype

COMPLEXITY_COLUMNS = ["hid", "relevance", "s_hat_P", "s_hat_Q", "d_hat",
                      "p0_up", "p0_down", "p0_unc", "called",
                      "q1_up", "q1_down", "q1_unc", "source"]
COLUMNS_C = ["s_hat_P", "s_hat_Q", "d_hat", "relevance"]
P0_COLUMNS = ["p0_up", "p0_down", "p0_unc"]
Q1_COLUMNS = ["q1_up", "q1_down", "q1_unc"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_ids(frame, name="table"):
    require("hid" in frame, f"{name}: missing hid")
    require(len(frame) > 0, f"{name}: empty table")
    require(frame.hid.map(lambda x: isinstance(x, str) and bool(x)).all(),
            f"{name}: hid must contain nonempty strings")
    require(frame.hid.is_unique, f"{name}: duplicate hid")


def validate_headlines(frame):
    validate_ids(frame, "headlines")
    require({"ticker", "date", "text", "split", "company"}.issubset(frame),
            "headlines: v1.1 requires ticker/date/text/split/company")
    for key in ("ticker", "date", "text", "split", "company"):
        require(frame[key].map(lambda x: isinstance(x, str) and bool(x.strip())).all(),
                f"headlines: {key} must contain nonempty strings")
    dates = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="coerce")
    require(dates.notna().all() and (dates.dt.strftime("%Y-%m-%d") == frame.date).all(),
            "headlines: invalid ISO date")
    require(((frame.date >= "2018-01-01") & (frame.date <= "2021-12-31")).all(),
            "headlines: date outside course data range")
    expected = np.where(frame.date <= "2020-12-31", "train",
                        np.where(frame.date <= "2021-05-31", "val", "test"))
    require(np.array_equal(expected, frame.split.to_numpy()),
            "headlines: split must follow original headline date")
    return {"rows": len(frame), "splits": frame.split.value_counts().to_dict()}


def validate_complexity(frame, headlines, rho_zero=False):
    validate_ids(frame, "complexity")
    require(list(frame.columns) == COMPLEXITY_COLUMNS, "complexity: expected 13 columns in interface order")
    validate_ids(headlines, "headlines")
    require(len(frame) == len(headlines) and set(frame.hid) == set(headlines.hid),
            "complexity: exact headline hid coverage is required")
    require(not frame.isna().any().any(), "complexity: null fields are forbidden by B's current contract")
    for key, upper in (("relevance", 10), ("called", 1)):
        require(is_integer_dtype(frame[key]) and not is_bool_dtype(frame[key]),
                f"complexity: {key} must have integer dtype")
        require(frame[key].between(0, upper).all(), f"complexity: invalid {key} range")
    for key in COMPLEXITY_COLUMNS[2:8] + Q1_COLUMNS:
        require(is_float_dtype(frame[key]), f"complexity: {key} must have float dtype")
        values = frame[key].to_numpy(dtype=float)
        require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(),
                f"complexity: {key} must be finite and in [0,1]")
    p, q = frame[P0_COLUMNS].to_numpy(float), frame[Q1_COLUMNS].to_numpy(float)
    for name, values in (("P0", p), ("Q1", q)):
        require(np.allclose(values.sum(1), 1, atol=1e-3, rtol=0), f"complexity: {name} must sum to one")
    called = frame.called.to_numpy(bool)
    require(np.isin(q[called], [0., 1.]).all() and np.all(q[called].sum(1) == 1),
            "complexity: called=1 requires one-hot Q1")
    require(np.allclose(q[~called], p[~called], atol=1e-6, rtol=0),
            "complexity: called=0 requires Q1=P0")
    require(frame.source.isin(["probe", "true"]).all(), "complexity: invalid source")
    if rho_zero:
        require(not called.any(), "complexity: rho=0 requires called=0 for all headlines")
    return {"rows": len(frame), "called": int(called.sum()), "source_true": int((frame.source == "true").sum())}


def validate_embeddings(directory, headlines, check_finite=True):
    directory = Path(directory)
    matrix = np.load(directory / "gte.npy", mmap_mode="r")
    index = json.loads((directory / "hid_index.json").read_text(encoding="utf-8"))
    require(matrix.shape == (len(headlines), 1024), "embeddings: expected [all_headlines,1024]")
    require(matrix.dtype in (np.dtype("float16"), np.dtype("float32")), "embeddings: expected float16/float32")
    require(isinstance(index, dict) and set(index) == set(headlines.hid), "embeddings: hid coverage mismatch")
    rows = list(index.values())
    require(all(type(i) is int for i in rows) and set(rows) == set(range(len(headlines))),
            "embeddings: hid_index must be a complete bijection")
    if check_finite:
        for start in range(0, len(matrix), 8192):
            chunk = matrix[start:start + 8192]
            require(np.isfinite(chunk).all(), "embeddings: non-finite values")
            require((np.linalg.norm(chunk.astype(np.float32), axis=1) > 0).all(),
                    "embeddings: zero vectors are not valid GTE outputs")
    return {"rows": len(matrix), "dimension": 1024, "dtype": str(matrix.dtype)}
