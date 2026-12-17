"""Date-safe price windows and Selection–Memory–Fusion retrieval (Algorithm 1)."""

import json
import re
from collections import defaultdict

from pathlib import Path

import numpy as np
import pandas as pd


def date_column(frame):
    # Day-level close-to-next-close research convention. No time-zone inference.
    if not frame.date.astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Dates must already be market-local YYYY-MM-DD")
    return (
        pd.to_datetime(frame.date, format="%Y-%m-%d").values.astype("datetime64[D]").astype(int)
    )


def canonical(symbol):
    return str(symbol).strip().lstrip("$").upper()


def affected_set(raw):
    if isinstance(raw, str):
        raw = re.split(r"[,，、;；|]", raw)
    if not isinstance(raw, (tuple, list, np.ndarray)):
        raise ValueError("Affected stocks must be a list or comma-separated string")
    return {canonical(x) for x in raw if canonical(x)}


def read_news(root, annotations=None):
    root = Path(root)
    hl = pd.read_parquet(root / "headlines.parquet")
    path = Path(annotations) if annotations else root / "relevance.parquet"
    scores = (
        pd.read_json(path, lines=True, dtype={"hid": str})
        if path.suffix == ".jsonl"
        else pd.read_parquet(path)
    )
    if (
        not {"hid", "ticker", "date", "text"} <= set(hl)
        or hl[["hid", "ticker", "date", "text"]].isna().any().any()
    ):
        raise ValueError("Missing headline fields")
    if not {"hid", "relevance", "duration", "affected"} <= set(scores):
        raise ValueError("Expected relevance, duration and affected, not a Lite complexity table")
    if (
        hl.hid.duplicated().any()
        or scores.hid.duplicated().any()
        or set(hl.hid) != set(scores.hid)
    ):
        raise ValueError("Headline and annotation IDs must match one-to-one")
    df = hl.merge(scores, on="hid", how="left", validate="1:1")
    if "input_sha256" in df:
        from .features import input_hash

        if not all(input_hash(r) == r.input_sha256 for r in df.itertuples()):
            raise ValueError("Stale annotations: article or prompt inputs changed")
    if "parse_ok" in df and not df.parse_ok.eq(1).all():
        raise ValueError("Failed LLM annotations must be retried before building the dataset")
    for col, maximum in (("relevance", 10), ("duration", 30)):
        v = pd.to_numeric(df[col], errors="raise")
        if not v.between(0, maximum).all() or (col == "duration" and not (v % 1 == 0).all()):
            raise ValueError(f"Invalid {col}")
        df[col] = v
    return df.reset_index(drop=True)


class NewsMemory:
    """Route each event to every affected in-universe ticker, then enforce its lifetime."""

    def __init__(self, news, tickers, threshold=5, target_scored=False):
        self.news = news
        self.days = date_column(news)
        self.expires = self.days + news.duration.to_numpy(dtype=np.int64)
        self.ids = news.hid.to_numpy()
        self.scores = news.relevance.to_numpy()
        self.texts = news.text.to_numpy()
        self.sources = news.ticker.map(canonical).to_numpy()
        self.events = defaultdict(list)
        known = {canonical(t) for t in tickers}
        for i in np.argsort(self.days, kind="stable"):
            if self.scores[i] < threshold:
                continue
            # In paired data, ticker is the assessed target; never transfer its score.
            # Single-feed archives have only one score for all affected symbols.
            affected = affected_set(news.affected.iat[i])
            if target_scored:
                affected &= {self.sources[i]}
            else:
                affected.add(self.sources[i])
            for symbol in affected & known:
                self.events[symbol].append(int(i))

    def windows(self, symbol, queries, k):
        """Yield indices in relevance order. queries are (as-of day, earliest allowed day)."""
        symbol = canonical(symbol)
        events = self.events.get(symbol, [])
        pos, active, last = 0, [], None
        for day, lower in queries:
            if last is not None and day < last:
                raise ValueError("Memory queries must be chronological")
            last = day
            while pos < len(events) and self.days[events[pos]] <= day:
                active.append(events[pos])
                pos += 1
            active = [i for i in active if self.expires[i] >= day]
            eligible = [i for i in active if lower is None or self.days[i] >= lower]
            # Same publication may appear in several ticker feeds.
            eligible.sort(
                key=lambda i: (
                    -float(self.scores[i]),
                    -int(self.days[i]),
                    self.sources[i] != symbol,
                    self.ids[i],
                )
            )
            selected, seen = [], set()
            for i in eligible:
                key = (self.days[i], self.texts[i])
                if key not in seen:
                    seen.add(key)
                    selected.append(i)
                    if len(selected) == k:
                        break
            yield selected
