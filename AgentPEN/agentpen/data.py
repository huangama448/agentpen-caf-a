"""Date-safe price windows and Selection–Memory–Fusion retrieval (Algorithm 1)."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset


def split_day(day, market):
    bounds = {
        "CMIN": ("2018-01-01", "2020-12-31", "2021-05-31", "2021-12-31"),
        "AgentPEN-US": ("2014-01-01", "2015-07-31", "2015-09-30", "2015-12-31"),
    }
    start, train, val, end = bounds[market]
    if start <= day <= end:
        return "train" if day <= train else ("val" if day <= val else "test")
    return None


def date_column(frame):
    # Day-level close-to-next-close research convention. No time-zone inference.
    if not frame.date.astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("Dates must already be market-local YYYY-MM-DD")
    return pd.to_datetime(frame.date, format="%Y-%m-%d").values.astype("datetime64[D]").astype(int)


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
    if hl.hid.duplicated().any() or scores.hid.duplicated().any() or set(hl.hid) != set(scores.hid):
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


@dataclass
class Record:
    ticker: str
    day: str
    next_day: str
    split: str
    price: np.ndarray
    y: int
    selected: list


def records(
    prices,
    news,
    *,
    market="CMIN",
    length=5,
    k=10,
    threshold=5,
    window_only=False,
    adjust_hilo=False,
    only_with_news=False,
    target_scored=False,
):
    if length < 2 or k < 1 or not 0 <= threshold <= 10:
        raise ValueError("Invalid L, K or threshold")
    df = prices.copy()
    df["ticker"] = df.ticker.map(canonical)
    df["day"] = date_column(df)
    if df.duplicated(["ticker", "day"]).any():
        raise ValueError("Duplicate daily stock price")
    memory = NewsMemory(news, df.ticker.unique(), threshold, target_scored)
    calendar = np.unique(df.day.to_numpy())
    result, boundary, missing = [], 0, 0
    for symbol, group in df.groupby("ticker", sort=True):
        group = group.sort_values("day")
        days, dates = group.day.to_numpy(), group.date.to_numpy()
        loc = np.searchsorted(calendar, days)
        prepared = {"movement", "high_rel", "low_rel"} <= set(group)
        if prepared:
            if adjust_hilo or "adjclose" in group:
                raise ValueError("For pre-normalized prices supply relative fields only")
            # AgentPEN-US already supplies movement and normalized highs and lows.
            features = group[["movement", "high_rel", "low_rel"]].to_numpy(dtype=np.float32)
            target_returns = features[:, 0]
            lookbehind = length - 1
        else:
            cols = group[["adjclose", "high", "low"]].to_numpy(dtype=np.float64, copy=True)
            cols[~np.isfinite(cols) | (cols <= 0)] = np.nan
            if adjust_hilo:
                close = group.close.to_numpy(dtype=float)
                cols[:, 1:] *= (cols[:, 0] / np.where(close > 0, close, np.nan))[:, None]
            features = np.full_like(cols, np.nan, dtype=np.float32)
            features[1:] = cols[1:] / cols[:-1, :1] - 1.0
            target_returns = np.r_[np.nan, np.diff(cols[:, 0])]
            lookbehind = length
        positions = []
        for end in range(lookbehind, len(group) - 1):
            split = split_day(dates[end], market)
            if not split:
                continue
            if split_day(dates[end + 1], market) != split:
                boundary += 1
                continue
            if (
                loc[end + 1] - loc[end - lookbehind] != lookbehind + 1
                or not np.isfinite(features[end - length + 1 : end + 1]).all()
                or not np.isfinite(target_returns[end + 1])
            ):
                missing += 1
                continue
            positions.append((end, split))
        queries = ((days[e], days[e - length + 1] if window_only else None) for e, _ in positions)
        for (end, split), chosen in zip(positions, memory.windows(symbol, queries, k), strict=True):
            if not chosen and only_with_news:
                continue
            y = int(target_returns[end + 1] > 0)
            result.append(
                Record(
                    symbol,
                    dates[end],
                    dates[end + 1],
                    split,
                    features[end - length + 1 : end + 1].copy(),
                    y,
                    chosen,
                )
            )
    return result, {"purged_boundaries": boundary, "invalid_price_windows": missing}


def filter_manifest(rows, path):
    """Strictly match a supplied membership list, never replace computed targets."""
    manifest = pd.read_csv(path, dtype=str, keep_default_na=False)
    fields = {"ticker", "as_of", "forecast_date", "split"}
    if not fields <= set(manifest):
        raise ValueError(f"Sample manifest needs {sorted(fields)}")
    lookup = {(r.ticker, r.day): r for r in rows}
    chosen = set()
    for r in manifest.itertuples():
        key = (canonical(r.ticker), r.as_of)
        if key in chosen or key not in lookup:
            raise ValueError(f"Duplicate or unavailable stock-date {key}")
        record = lookup[key]
        if (
            record.split != r.split
            or record.next_day != r.forecast_date
            or ("y" in manifest and str(record.y) != r.y)
        ):
            raise ValueError(f"Manifest split, date or label mismatch at {key}")
        chosen.add(key)
    return [r for r in rows if (r.ticker, r.day) in chosen]


class Market:
    def __init__(self, root, annotations=None, sample_index=None, **options):
        root = Path(root)
        self.k = options.get("k", 10)
        self.news = read_news(root, annotations)
        emb = root / "emb"
        self.matrix = np.load(emb / "gte.npy", mmap_mode="r", allow_pickle=False)
        idx = json.loads((emb / "hid_index.json").read_text(encoding="utf-8"))
        if self.matrix.shape != (len(self.news), 1024) or set(self.news.hid) != set(idx):
            raise ValueError("GTE dimensions or IDs differ")
        if any(type(v) is not int for v in idx.values()) or set(idx.values()) != set(
            range(len(idx))
        ):
            raise ValueError("GTE index must be a bijection")
        self.rows = np.array([idx[h] for h in self.news.hid], dtype=np.int64)
        if (emb / "gte_meta.json").exists():
            from .features import fingerprint

            meta = json.loads((emb / "gte_meta.json").read_text(encoding="utf-8"))
            expected = meta.get("identity", meta).get("headline_hid_text_sha256")
            if expected and fingerprint(self.news.iloc[np.argsort(self.rows)]) != expected:
                raise ValueError("GTE and article contents differ")
        data, self.audit = records(pd.read_parquet(root / "prices.parquet"), self.news, **options)
        if sample_index is not None:
            self.audit["before_manifest"] = len(data)
            data = filter_manifest(data, sample_index)
        self.parts = {s: [r for r in data if r.split == s] for s in ("train", "val", "test")}
        self.audit["splits"] = {
            s: dict(rows=len(rs), up=sum(r.y for r in rs), empty=sum(not r.selected for r in rs))
            for s, rs in self.parts.items()
        }
        if not all(self.parts.values()):
            raise ValueError(f"Empty split: {self.audit}")


class Windows(Dataset):
    def __init__(self, market, split):
        self.market, self.rows = market, market.parts[split]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row, m = self.rows[i], self.market
        vectors = np.zeros((m.k, 1024), dtype=np.float32)
        n = len(row.selected)
        if n:
            vectors[:n] = m.matrix[m.rows[row.selected]]
            if not np.isfinite(vectors[:n]).all():
                raise ValueError("Nonfinite active GTE embedding")
        return row.price, vectors, np.arange(m.k) < n, row.y
