"""CMIN -> scheme sections 5.2-5.6 and 12.2, without invented LLM scores.

Run initially with --stage prepare (the default), then --stage formal after B
delivers relevance. Auxiliary provenance lives separately from frozen interfaces.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
LOOKBACK, MAX_HEADLINES = 5, 10
ORIGINAL_COUNTS = {"US": {"train": 5633, "val": 586, "test": 862},
                   "CN": {"train": 3506, "val": 821, "test": 1040}}
HEADLINE_CORE_COLUMNS = ["hid", "ticker", "date", "text", "split"]
# v1.1: append company; preserve the five existing columns and all stable IDs.
HEADLINE_SCHEMA = pa.schema([(k, pa.string()) for k in (*HEADLINE_CORE_COLUMNS, "company")])
SAMPLE_SCHEMA = pa.schema([
    ("sid", pa.string()), ("ticker", pa.string()), ("T", pa.string()),
    ("split", pa.string()), ("y", pa.int8()),
    ("price_feat", pa.list_(pa.float32(), 15)),
    ("hids", pa.list_(pa.string(), 10)),
    ("day_idx", pa.list_(pa.int8(), 10)),
    ("mask", pa.list_(pa.int8(), 10)),
])


def split_for_date(date: str) -> str | None:
    if "2018-01-01" <= date <= "2020-12-31":
        return "train"
    if "2021-01-01" <= date <= "2021-05-31":
        return "val"
    if "2021-06-01" <= date <= "2021-12-31":
        return "test"
    return None


def validate_headlines(headlines: pd.DataFrame, market: str | None = None) -> None:
    """Check the B/C interface, including ORIGINAL headline-date splits."""
    if list(headlines) != HEADLINE_SCHEMA.names:
        raise ValueError(f"Headline columns must be {HEADLINE_SCHEMA.names}")
    for column in HEADLINE_SCHEMA.names:
        values = headlines[column]
        if values.isna().any() or not values.map(lambda v: isinstance(v, str)).all() or values.str.strip().eq("").any():
            raise ValueError(f"Headline {column} must contain nonempty strings")
    if headlines.hid.duplicated().any():
        raise ValueError("Headline hid must be unique")
    dates = headlines["date"]
    if not dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all() or pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce").isna().any():
        raise ValueError("Headline date must be a valid YYYY-MM-DD calendar date")
    expected = dates.map({d: split_for_date(d) for d in dates.unique()})
    if expected.isna().any() or not headlines["split"].eq(expected).all():
        raise ValueError("Headline split must follow original headline date, not sample target/mapped trading day")
    if market == "CN" and not headlines.company.eq(headlines.ticker).all():
        raise ValueError("CN company must equal the source stock short name (ticker)")


def iso_date(value: Any) -> str:
    """Use calendar date only: deliberately no created_at timezone conversion."""
    text = str(value).strip()
    if re.fullmatch(r"\d{8}", text):
        text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
    return pd.Timestamp(text).strftime("%Y-%m-%d")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_table(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            with path.open(encoding=encoding, newline="") as handle:
                sample = handle.read(8192)
            # Explicitly recognize tab-separated US raw data even with embedded commas.
            delimiter = "\t" if "\t" in sample.splitlines()[0] else ","
            return pd.read_csv(path, sep=delimiter, encoding=encoding, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unsupported encoding: {path}")


def cn_news_records(market_root: Path, archive: Path | None = None):
    """Stream identical source files; a local Git archive avoids small-file I/O."""
    if archive is not None:
        with tarfile.open(archive, "r|", bufsize=1024 * 1024) as handle:
            found = False
            files_read = 0
            for member in handle:
                parts = Path(member.name).parts
                if not member.isfile() or len(parts) != 5 or parts[:3] != ("CMIN-CN", "news", "preprocessed"):
                    continue
                found = True
                files_read += 1
                if files_read % 25000 == 0:
                    print(f"[CN] Read {files_read} source news files", flush=True)
                payload = handle.extractfile(member)
                yield parts[3], parts[4], payload.read().decode("utf-8-sig"), member.name
            if not found:
                raise FileNotFoundError("No CMIN-CN/news/preprocessed files in archive")
    else:
        news_dir = market_root / "news" / "preprocessed"
        found = False
        for directory in sorted(news_dir.iterdir()):
            if not directory.is_dir():
                continue
            for file in sorted(directory.iterdir()):
                if file.is_file():
                    found = True
                    yield directory.name, file.stem, file.read_text(encoding="utf-8-sig"), str(file)
        if not found:
            raise FileNotFoundError(f"Missing CN preprocessed JSONL: {news_dir}")


def clean_headlines(market_root: Path, market: str, excluded_tickers: set[str] | None = None,
                    cn_news_archive: Path | None = None) -> tuple[pd.DataFrame, dict]:
    rows: list[dict] = []
    stats: Counter = Counter()
    if market == "US":
        files = sorted((market_root / "news" / "raw").glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"Missing US raw news CSVs: {market_root / 'news/raw'}")
        for file in files:
            frame = read_table(file)
            frame.columns = [str(c).strip().lower() for c in frame.columns]
            required = {"date", "title", "name"}
            if not required.issubset(frame):
                raise ValueError(f"{file}: expected date/title/name columns, got {list(frame.columns)}")
            for record in frame.to_dict("records"):
                stats["raw_rows"] += 1
                ticker = str(record.get("ticker", "") or file.stem).strip()
                rows.append({"ticker": ticker, "date": record["date"], "text": record["title"], "company": record["name"]})
    else:
        for ticker, date, content, source_name in cn_news_records(market_root, cn_news_archive):
            for line_number, line in enumerate(content.splitlines(), 1):
                if not line.strip():
                    continue
                stats["raw_rows"] += 1
                try:
                    record = json.loads(line)
                    tokens = record["text"]
                    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
                        raise ValueError("text must be a list of strings")
                    # Preserve every supplied character, including explicit spaces.
                    rows.append({"ticker": ticker, "date": date, "text": "".join(tokens), "company": ticker})
                except (ValueError, KeyError) as error:
                    raise ValueError(f"{source_name}:{line_number}: {error}") from error

    cleaned, seen = [], set()
    for row in rows:
        if row["ticker"] in (excluded_tickers or set()):
            stats["excluded_ticker_rows"] += 1
            continue
        if not row["ticker"]:
            raise ValueError("Empty ticker in raw news")
        try:
            date = iso_date(row["date"])
        except (ValueError, TypeError):
            stats["invalid_date"] += 1
            continue
        split = split_for_date(date)
        if split is None:
            stats["outside_period"] += 1
            continue
        text = str(row["text"])
        if (len(text.split()) < 4 if market == "US" else len(text.strip()) < 6):
            stats["too_short"] += 1
            continue
        key = (row["ticker"], date, text)
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        company = row["company"]
        if not isinstance(company, str) or not company.strip():
            raise ValueError(f"Missing source company name for {row['ticker']} {date}; do not substitute ticker")
        cleaned.append({"ticker": row["ticker"], "date": date, "text": text, "split": split, "company": company})
    cleaned.sort(key=lambda x: (x["ticker"], x["date"], x["text"]))
    for index, row in enumerate(cleaned, 1):
        row["hid"] = f"{market}_{index:06d}"
    frame = pd.DataFrame(cleaned, columns=HEADLINE_SCHEMA.names)
    validate_headlines(frame, market)
    stats["clean_rows"] = len(frame)
    stats["tickers"] = frame.ticker.nunique()
    stats["company_source"] = "raw news CSV name column" if market == "US" else "source stock short name (ticker)"
    return frame, dict(stats)


def normalize_column(column: str) -> str:
    return re.sub(r"[\s_]+", "", str(column).lower())


def load_prices(market_root: Path, market: str, ticker_map: dict[str, str] | None = None,
                excluded_stems: set[str] | None = None) -> tuple[pd.DataFrame, dict]:
    files = sorted((market_root / "price" / "raw").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No raw price CSV files: {market_root / 'price/raw'}")
    ticker_map = ticker_map or {}
    frames, fallback_tickers = [], []
    for file in files:
        if file.stem in (excluded_stems or set()):
            continue
        frame = read_table(file)
        frame = frame.rename(columns={c: normalize_column(c) for c in frame.columns})
        if not {"date", "high", "low", "close"}.issubset(frame):
            raise ValueError(f"{file}: required Date, High, Low, Close; got {list(frame)}")
        ticker = ticker_map.get(file.stem, file.stem)
        if "adjclose" not in frame:
            if market != "CN":
                raise ValueError(f"{file}: US requires Adj Close")
            frame["adjclose"] = frame["close"]
            fallback_tickers.append(ticker)
        frame["date"] = frame["date"].map(iso_date)
        frame = frame.sort_values("date", kind="stable").reset_index(drop=True)
        if frame.date.duplicated().any():
            raise ValueError(f"{file}: duplicate price dates; no silent deduplication")
        for column in ("high", "low", "close", "adjclose"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        # Keep invalid rows in the calendar, so windows cannot bridge missing prices.
        values = frame[["high", "low", "close", "adjclose"]].to_numpy(dtype=float)
        valid = np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)
        frame["valid_raw"] = valid
        adjusted = frame.adjclose.where(valid)
        previous = adjusted.shift(1)
        coefficient = adjusted / frame.close
        frame["p_close"] = adjusted / previous - 1
        frame["p_high"] = frame.high.where(valid) * coefficient / previous - 1
        frame["p_low"] = frame.low.where(valid) * coefficient / previous - 1
        frame["prev_date"] = frame.date.shift(1)
        frame["prev_adjclose"] = previous
        frame["next_date"] = frame.date.shift(-1)
        frame["next_adjclose"] = adjusted.shift(-1)
        frame["y"] = np.where(adjusted.notna() & frame.next_adjclose.notna(),
                               (frame.next_adjclose > adjusted).astype(int), -1)
        frame["ticker"] = ticker
        frames.append(frame[["ticker", "date", "prev_date", "prev_adjclose", "next_date", "close", "high", "low", "adjclose",
                             "next_adjclose", "p_close", "p_high", "p_low", "y", "valid_raw"]])
    merged = pd.concat(frames, ignore_index=True)
    if merged.duplicated(["ticker", "date"]).any():
        raise ValueError("Price file mapping creates duplicate ticker/date keys")
    return merged, {"tickers": merged.ticker.nunique(), "rows": len(merged),
                    "invalid_raw_rows": int((~merged.valid_raw).sum()),
                    "cn_close_fallback_tickers": fallback_tickers}


def validate_relevance(headlines: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    if not {"hid", "relevance"}.issubset(scores):
        raise ValueError("Relevance table must contain hid and relevance")
    if scores.hid.duplicated().any():
        raise ValueError("Duplicate hid in relevance table")
    reject_foreign_hids(headlines, scores, "Relevance")
    merged = headlines.merge(scores[["hid", "relevance"]], on="hid", how="left", validate="one_to_one")
    values = pd.to_numeric(merged.relevance, errors="coerce")
    if values.isna().any():
        raise ValueError(f"Missing/invalid relevance for {int(values.isna().sum())} headlines; ask B for complete scores")
    if ((values < 0) | (values > 10) | (values != np.floor(values))).any():
        raise ValueError("Relevance must be an integer in [0,10]")
    merged["relevance"] = values.astype(int)
    return merged


def validate_p0(headlines: pd.DataFrame, p0: pd.DataFrame) -> pd.DataFrame:
    columns = ["p0_up", "p0_down", "p0_unc"]
    if not {"hid", *columns}.issubset(p0) or p0.hid.duplicated().any():
        raise ValueError("P0 requires unique hid and p0_up/p0_down/p0_unc (see interfaces.md)")
    reject_foreign_hids(headlines, p0, "P0")
    merged = headlines.merge(p0[["hid", *columns]], on="hid", how="left", validate="one_to_one")
    values = merged[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or not np.allclose(values.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError("P0 must cover all headlines with finite normalized probabilities")
    merged[columns] = values
    return merged


def reject_foreign_hids(headlines: pd.DataFrame, table: pd.DataFrame, name: str) -> None:
    """Reject mixed releases/markets instead of silently ignoring extra rows."""
    if table.hid.isna().any() or not table.hid.map(lambda x: isinstance(x, str) and bool(x)).all():
        raise ValueError(f"{name} hid must contain nonempty strings")
    extra = set(table.hid) - set(headlines.hid)
    if extra:
        raise ValueError(f"{name} has {len(extra)} foreign hid values; wrong market or headline snapshot")


def build_samples(headlines: pd.DataFrame, prices: pd.DataFrame, market: str,
                  mode: str = "temporary", scores: pd.DataFrame | None = None,
                  p0: pd.DataFrame | None = None,
                  cohort: pd.DataFrame | None = None) -> tuple[list[dict], list[dict], dict]:
    if mode not in {"temporary", "formal", "B3", "B5"}:
        raise ValueError(f"Unknown mode: {mode}")
    source = headlines.copy()
    if mode in {"formal", "B5"}:
        if scores is None:
            raise ValueError("Formal/B5 samples require B's actual relevance table")
        source = validate_relevance(source, scores)
    if mode == "B5":
        if p0 is None:
            raise ValueError("B5 requires B's P0 table")
        source = validate_p0(source, p0)
    if mode in {"B3", "B5"} and cohort is None:
        raise ValueError("B3/B5 must use the fixed formal cohort for a paired comparison")
    cohort_keys = set(zip(cohort["ticker"], cohort["T"])) if cohort is not None else None
    if cohort is not None and (len(cohort_keys) != len(cohort) or cohort.sid.duplicated().any()):
        raise ValueError("Formal cohort contains duplicate sample keys")
    by_ticker = {str(t): g.to_dict("records") for t, g in source.groupby("ticker", sort=False)}
    price_tickers = set(prices.ticker.astype(str))
    unmatched = sorted(set(by_ticker) - price_tickers)
    if unmatched:
        raise ValueError(f"News tickers have no raw prices: {unmatched[:15]}. Provide --ticker-map; never guess mappings.")
    samples, audit = [], []
    excluded = Counter()
    # Other stocks expose missing rows in a stock's own price file. Never treat
    # an absent market trading day as if two non-adjacent observations were adjacent.
    market_calendar = sorted(prices.date.unique().tolist())
    market_position = {date: i for i, date in enumerate(market_calendar)}
    for ticker, frame in prices.groupby("ticker", sort=True):
        frame = frame.sort_values("date").reset_index(drop=True)
        calendar = frame.date.tolist()
        stock_position = {date: i for i, date in enumerate(calendar)}
        daily = defaultdict(list)
        for row in by_ticker.get(str(ticker), []):
            mapped_index = bisect.bisect_left(market_calendar, row["date"])
            if mapped_index < len(market_calendar):
                stock_index = stock_position.get(market_calendar[mapped_index])
                if stock_index is not None:
                    daily[stock_index].append(row)
        # Start at 5, not 4: feature on the first input day needs its prior close.
        for end in range(LOOKBACK, len(frame) - 1):
            T = calendar[end]
            split = split_for_date(T)
            if split is None or (cohort_keys is not None and (ticker, T) not in cohort_keys):
                continue
            window = frame.iloc[end - 4:end + 1]
            position = market_position[T]
            if (position < 5 or position + 1 >= len(market_calendar) or
                window.date.tolist() != market_calendar[position - 4:position + 1] or
                window.iloc[0].prev_date != market_calendar[position - 5] or
                frame.iloc[end].next_date != market_calendar[position + 1]):
                excluded["missing_market_trading_day"] += 1
                continue
            features = window[["p_close", "p_high", "p_low"]].to_numpy(dtype=np.float32)
            target = frame.iloc[end]
            if not np.isfinite(features).all() or int(target.y) not in (0, 1):
                excluded["invalid_price_or_label"] += 1
                continue
            candidates = []
            for day in range(end - 4, end + 1):
                for row in daily.get(day, []):
                    if row["date"] > T:
                        raise AssertionError("Future headline encountered")
                    if mode in {"formal", "B5"} and row["relevance"] < 5:
                        continue
                    candidates.append({**row, "day_idx": day - (end - 4), "mapped_date": calendar[day]})
            if not candidates and mode in {"temporary", "formal"}:
                excluded["no_eligible_news"] += 1
                continue
            # Stable HID tiebreaker resolves exact equal score/date without randomness.
            candidates.sort(key=lambda r: r["hid"])
            candidates.sort(key=lambda r: r["date"], reverse=True)
            if mode in {"formal", "B5"}:
                candidates.sort(key=lambda r: r["relevance"], reverse=True)
            selected = candidates[:MAX_HEADLINES]
            # B5 is B2 + deletion; do not refill from below the original top 10.
            if mode == "B5":
                selected = [r for r in selected if abs(r["p0_up"] - r["p0_down"]) >= 0.1]
            count = len(selected)
            sid = f"{market}_{ticker}_{T}"
            samples.append({"sid": sid, "ticker": str(ticker), "T": T, "split": split,
                            "y": int(target.y), "price_feat": features.reshape(-1).tolist(),
                            "hids": [r["hid"] for r in selected] + [""] * (10 - count),
                            "day_idx": [r["day_idx"] for r in selected] + [0] * (10 - count),
                            "mask": [1] * count + [0] * (10 - count)})
            audit.append({"sid": sid, "price_dates": window.date.tolist(),
                          "first_feature_prev_date": str(window.iloc[0].prev_date),
                          "label_next_date": str(target.next_date),
                          "headline_dates": [r["date"] for r in selected],
                          "headline_mapped_dates": [r["mapped_date"] for r in selected],
                          "label_crosses_split": split_for_date(str(target.next_date)) != split})
    if cohort_keys is not None and set((s["ticker"], s["T"]) for s in samples) != cohort_keys:
        raise ValueError("Variant cohort differs from formal cohort; investigate missing prices/data")
    if cohort is not None:
        check_paired_cohort(cohort, pd.DataFrame(samples, columns=SAMPLE_SCHEMA.names))
    counts = {}
    for split in ("train", "val", "test"):
        labels = [r["y"] for r in samples if r["split"] == split]
        counts[split] = {"samples": len(labels), "up": sum(labels), "down": len(labels) - sum(labels),
                         "up_ratio": sum(labels) / len(labels) if labels else None,
                         "original_paper_samples": ORIGINAL_COUNTS[market][split]}
    return samples, audit, {"mode": mode, "total": len(samples), "splits": counts,
                             "excluded": dict(excluded),
                             "cross_split_label_count": sum(r["label_crosses_split"] for r in audit)}


def save_samples(out: Path, name: str, rows: list[dict], audit: list[dict]) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=SAMPLE_SCHEMA), out / name)
    audit_path = out / (Path(name).stem + "_audit.jsonl")
    with audit_path.open("w", encoding="utf-8") as handle:
        for row in audit:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def check_paired_cohort(formal: pd.DataFrame, variant: pd.DataFrame) -> None:
    """Allow only the headline view to change between B2/B3/B5/CAF@B3."""
    for frame in (formal, variant):
        if frame.sid.duplicated().any():
            raise ValueError("Paired cohort contains duplicate sid")
    left = formal.sort_values("sid").reset_index(drop=True)
    right = variant.sort_values("sid").reset_index(drop=True)
    columns = ["sid", "ticker", "T", "split", "y"]
    if len(left) != len(right) or not np.array_equal(left[columns].to_numpy(), right[columns].to_numpy()):
        raise ValueError("Paired cohort SID/stock/date/split/label differs")
    if len(left) and not np.array_equal(np.stack(left.price_feat), np.stack(right.price_feat)):
        raise ValueError("Paired cohort price features differ")


def check_no_leak(samples: pd.DataFrame, headlines: pd.DataFrame, audits: list[dict] | None = None) -> None:
    """Fail closed on future, unknown, mismatched and malformed sample entries."""
    if headlines.hid.duplicated().any() or samples.sid.duplicated().any():
        raise AssertionError("Duplicate IDs")
    lookup = headlines.set_index("hid").to_dict("index")
    audit_map = {r["sid"]: r for r in audits} if audits is not None else None
    if audits is not None:
        assert len(audit_map) == len(audits), "Duplicate audit sid"
        assert set(audit_map) == set(samples.sid), "Audit/sample SID coverage differs"
    for sample in samples.to_dict("records"):
        T = str(sample["T"])
        assert sample["split"] == split_for_date(T), "Wrong target split"
        assert int(sample["y"]) in (0, 1), "Invalid label"
        assert len(sample["price_feat"]) == 15 and np.isfinite(sample["price_feat"]).all()
        assert len(sample["hids"]) == len(sample["day_idx"]) == len(sample["mask"]) == 10
        active = []
        for hid, day, mask in zip(sample["hids"], sample["day_idx"], sample["mask"]):
            assert mask in (0, 1) and 0 <= day <= 4
            if not mask:
                assert hid == "", "Masked slot must use empty hid"
                assert day == 0, "Masked slot must use day_idx=0"
                continue
            assert hid in lookup, f"Unknown hid: {hid}"
            row = lookup[hid]
            assert row["ticker"] == sample["ticker"], "Cross-stock input in Lite"
            assert row["date"] <= T, "Future headline"
            active.append(hid)
        assert len(set(active)) == len(active), "Duplicate selected headline"
        if audit_map is not None:
            assert sample["sid"] in audit_map
            record = audit_map[sample["sid"]]
            dates = record["price_dates"]
            assert len(dates) == 5 and dates == sorted(set(dates)) and dates[-1] == T
            assert record["first_feature_prev_date"] < dates[0]
            assert record["label_next_date"] > T
            assert record["headline_dates"] == [lookup[hid]["date"] for hid in active]
            active_days = [int(d) for d, m in zip(sample["day_idx"], sample["mask"]) if m]
            assert record["headline_mapped_dates"] == [dates[d] for d in active_days]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["US", "CN"], required=True)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw/CMIN-Dataset")
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--log-root", type=Path, default=ROOT / "logs")
    parser.add_argument("--stage", choices=["prepare", "formal", "B3", "B5"], default="prepare")
    parser.add_argument("--relevance", type=Path)
    parser.add_argument("--p0", type=Path)
    parser.add_argument("--ticker-map", type=Path, help="Explicit JSON mapping raw price file stem -> news ticker")
    parser.add_argument("--data-policy", type=Path, help="Reviewed explicit exclusions and price filename aliases")
    parser.add_argument("--cn-news-archive", type=Path, help="Optional local tar of the verified clean CMIN source commit (no download)")
    args = parser.parse_args(argv)
    out = args.artifact_root / args.market
    out.mkdir(parents=True, exist_ok=True)
    market_root = args.raw_root / f"CMIN-{args.market}"
    stats_path = args.log_root / "data_stats.json"
    all_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    stats = all_stats.setdefault(args.market, {})
    if args.stage == "prepare":
        policy = json.loads(args.data_policy.read_text(encoding="utf-8")) if args.data_policy else {}
        if policy and policy.get("market") != args.market:
            raise ValueError("Data policy market mismatch")
        if args.cn_news_archive and args.market != "CN":
            raise ValueError("CN archive cannot be used for US")
        print(f"[{args.market}] Cleaning real headlines", flush=True)
        headlines, stats["headlines"] = clean_headlines(market_root, args.market, set(policy.get("exclude_news_tickers", [])), args.cn_news_archive)
        stats["headline_schema_version"] = "1.1_company"
        if args.cn_news_archive:
            stats["news_read_method"] = "local_tar_of_recorded_source_commit"
        print(f"[{args.market}] {len(headlines)} cleaned headlines; loading raw prices", flush=True)
        pq.write_table(pa.Table.from_pandas(headlines, schema=HEADLINE_SCHEMA, preserve_index=False), out / "headlines.parquet")
        mapping = json.loads(args.ticker_map.read_text(encoding="utf-8")) if args.ticker_map else policy.get("price_ticker_map")
        prices, stats["prices"] = load_prices(market_root, args.market, mapping, set(policy.get("exclude_price_stems", [])))
        stats["data_policy"] = policy
        stats["price_ticker_map"] = mapping or {}
        prices.to_parquet(out / "prices.parquet", index=False)
        print(f"[{args.market}] Building five-day samples", flush=True)
        rows, audit, stats["temporary"] = build_samples(headlines, prices, args.market)
        save_samples(out, "samples_tmp.parquet", rows, audit)
        headlines.sample(min(20, len(headlines)), random_state=2026).to_csv(out / "headline_quality_check_20.csv", index=False, encoding="utf-8-sig")
        selected_tickers = sorted(prices.ticker.unique())[:3]
        finite_features = np.isfinite(prices[["p_close", "p_high", "p_low"]].to_numpy(float)).all(axis=1)
        prices.loc[prices.ticker.isin(selected_tickers) & (prices.y >= 0) & finite_features].groupby("ticker", group_keys=False).head(5).to_csv(out / "price_manual_check_3x5.csv", index=False, encoding="utf-8-sig")
        name = "samples_tmp.parquet"
    else:
        headlines = pd.read_parquet(out / "headlines.parquet")
        prices = pd.read_parquet(out / "prices.parquet")
        relevance_path = args.relevance or ROOT / f"complexity/{args.market}_relevance.parquet"
        scores = pd.read_parquet(relevance_path) if args.stage != "B3" else None
        p0_path = args.p0 or ROOT / f"complexity/{args.market}_p0.parquet"
        p0 = pd.read_parquet(p0_path) if args.stage == "B5" else None
        cohort = pd.read_parquet(out / "samples.parquet") if args.stage in {"B3", "B5"} else None
        mode = "formal" if args.stage == "formal" else args.stage
        rows, audit, stats[mode] = build_samples(headlines, prices, args.market, mode, scores, p0, cohort)
        name = "samples.parquet" if mode == "formal" else f"samples_{mode.lower()}.parquet"
        save_samples(out, name, rows, audit)
    check_no_leak(pd.read_parquet(out / name), headlines, audit)
    stats["headline_content_sha256"] = hashlib.sha256((out / "headlines.parquet").read_bytes()).hexdigest()
    stats["rules"] = {"date_assignment": "date field/file name; no timezone inference",
                      "headline_split": "by original headline calendar date, not mapped trading day or sample target",
                      "calendar": "union of observed raw market price dates; missing stock rows cannot be bridged",
                      "label_boundary": "split by T exactly as scheme; cross-boundary labels counted, not purged",
                      "price_requirement": "five features require prior close plus next-day label",
                      "selection": "relevance desc, original date desc, hid asc"}
    write_json(stats_path, all_stats)
    print(json.dumps({"market": args.market, "stage": args.stage, "samples": len(rows), "path": str(out / name)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
