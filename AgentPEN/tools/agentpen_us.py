"""Import the author's public AgentPEN-US ZIP without running any downloaded code."""

import argparse
import ast
from collections import Counter
import datetime as dt
from email.utils import parsedate_to_datetime
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile
from zoneinfo import ZoneInfo

import pandas as pd

NY = ZoneInfo("America/New_York")
COMMIT = "56dfd1ecc714ff903c7d6c4fc472e0a846be55cd"


def available_day(stamp, file_day):
    """Conservative calendar approximation. Does not model exchange early closes."""
    published = parsedate_to_datetime(stamp)
    if published.tzinfo is None:
        raise ValueError(f"Missing time zone in {stamp!r}")
    when = published.astimezone(NY)
    earliest = when.date() + dt.timedelta(days=int(when.time() >= dt.time(16)))
    return when.date(), max(earliest, file_day)


def convert(archive, dst, companies=None):
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError("Choose an empty destination")
    companies = companies or {}
    stats = Counter()
    late_examples = []
    years = Counter()
    prices, headlines, seen = [], [], set()
    start = dt.date(2013, 12, 1)
    end = dt.date(2015, 12, 31)
    with zipfile.ZipFile(archive) as z:
        sha = z.comment.decode()
        if sha != COMMIT:
            raise ValueError(f"Expected repository archive at {COMMIT}")
        for name in sorted(z.namelist()):
            path = PurePosixPath(name)
            if path.suffix != ".txt":
                continue
            if path.parts[-3:-1] == ("price", "preprocessed"):
                frame = pd.read_csv(
                    io.BytesIO(z.read(name)), sep="\t", header=None, usecols=[0, 1, 3, 4]
                )
                frame.columns = ["date", "movement", "high_rel", "low_rel"]
                frame["ticker"] = path.stem
                prices.append(frame[frame.date.between(start.isoformat(), end.isoformat())])
            if path.parts[-4:-2] != ("tweet", "raw"):
                continue
            ticker = path.parent.name
            file_day = dt.date.fromisoformat(path.stem)
            for i, line in enumerate(z.read(name).decode("utf-8").split("\n"), 1):
                if not line.strip():
                    continue
                stats["raw_rows"] += 1
                try:
                    raw = ast.literal_eval(line)
                    text = raw["text"].strip()
                    pub, available = available_day(raw["created_at"], file_day)
                except Exception as exc:
                    raise ValueError(f"Malformed article at {name}:{i}") from exc
                years[pub.year] += 1
                if pub > file_day and len(late_examples) < 3:
                    late_examples.append(
                        {
                            "file": "/".join(path.parts[-4:]),
                            "line": i,
                            "created_at": raw["created_at"],
                        }
                    )
                stats["published_different_day"] += int(pub != file_day)
                stats["published_after_file_day"] += int(pub > file_day)
                stats["published_after_2015"] += int(pub > end)
                if not start <= available <= end:
                    stats["outside_available_range"] += 1
                    continue
                key = (ticker, available, text)
                if not text or key in seen:
                    stats["duplicate_or_empty"] += 1
                    continue
                seen.add(key)
                hid = f"AP_{ticker}_{file_day}_{i}"
                headlines.append(
                    (
                        hid,
                        ticker,
                        companies.get(ticker, ticker),
                        available.isoformat(),
                        text,
                        raw["created_at"],
                        file_day.isoformat(),
                    )
                )
    p = pd.concat(prices, ignore_index=True).sort_values(["ticker", "date"])
    h = pd.DataFrame(
        headlines, columns=["hid", "ticker", "company", "date", "text", "created_at", "file_day"]
    )
    stats.update(
        {
            "prices": len(p),
            "headlines": len(h),
            "price_symbols": p.ticker.nunique(),
            "news_symbols": h.ticker.nunique(),
        }
    )
    meta = dict(
        source="https://github.com/Shuqi-li/AgentPEN-US",
        revision=sha,
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        counts=dict(stats),
        published_year_ny=dict(sorted(years.items())),
        examples_after_file_day=late_examples,
        no_source_news=sorted(set(p.ticker) - set(h.ticker)),
        company_fallback=sorted(set(h.ticker) - set(companies)),
        date_policy="later of file date and New York publication day (add 1 if >=16:00)",
    )
    dst.mkdir(exist_ok=True, parents=True)
    p.to_parquet(dst / "prices.parquet", index=False)
    h.to_parquet(dst / "headlines.parquet", index=False)
    (dst / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta["counts"])
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "--companies",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "resources/companies.json",
        help="Optional JSON object mapping tickers to company names",
    )
    a = ap.parse_args()
    convert(a.archive, a.output, json.loads(a.companies.read_text()) if a.companies else {})
