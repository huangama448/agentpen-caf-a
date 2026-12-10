"""Check real prepare artifacts and create a local B/C handoff manifest."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.build_dataset import read_table, write_json
from scripts.check_a_inputs import check


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_market(market, stats):
    out = ROOT / "artifacts" / market
    raw_root = ROOT / "data/raw/CMIN-Dataset" / f"CMIN-{market}"
    result = check(market, ROOT / "artifacts", "prepare")
    if not result["ok"]:
        raise ValueError(result)
    prices = pd.read_parquet(out / "prices.parquet")
    samples = pd.read_parquet(out / "samples_tmp.parquet")
    headlines = pd.read_parquet(out / "headlines.parquet")
    lookup = prices.set_index(["ticker", "date"])
    target_keys = pd.MultiIndex.from_arrays([samples.ticker, samples["T"]], names=["ticker", "date"])
    if not np.array_equal(samples.y.to_numpy(), lookup.reindex(target_keys).y.to_numpy()):
        raise AssertionError("Sample label differs from exported price target")
    # Independent Decimal calculation from the ORIGINAL CSV, not exported features.
    reverse_map = {v: k for k, v in stats["price_ticker_map"].items()}
    selected = pd.read_csv(out / "price_manual_check_3x5.csv", keep_default_na=False)
    checks = []
    for row in selected.itertuples(index=False):
        stem = reverse_map.get(row.ticker, row.ticker)
        raw = read_table(raw_root / "price/raw" / f"{stem}.csv").sort_values("Date").reset_index(drop=True)
        position = raw.index[raw.Date == row.date].item()
        now, prev, after = raw.iloc[position], raw.iloc[position - 1], raw.iloc[position + 1]
        adj = Decimal(now.get("Adj Close", now.Close))
        prev_adj = Decimal(prev.get("Adj Close", prev.Close))
        factor = adj / Decimal(now.Close)
        expected = [adj / prev_adj - 1,
                    Decimal(now.High) * factor / prev_adj - 1,
                    Decimal(now.Low) * factor / prev_adj - 1]
        observed = [row.p_close, row.p_high, row.p_low]
        error = max(abs(float(a) - b) for a, b in zip(expected, observed))
        expected_label = int(Decimal(after.get("Adj Close", after.Close)) > adj)
        if error > 1e-12 or expected_label != row.y:
            raise AssertionError(f"Independent raw price check failed: {row.ticker} {row.date}")
        checks.append({"ticker": row.ticker, "date": row.date,
                       "raw_file": str((raw_root / "price/raw" / f"{stem}.csv").relative_to(ROOT)),
                       "previous_date": prev.Date, "previous_adjclose": str(prev_adj),
                       "next_date": after.Date, "adjustment_factor": str(factor),
                       "expected_p_close": str(expected[0]), "expected_p_high": str(expected[1]),
                       "expected_p_low": str(expected[2]), "expected_y": expected_label,
                       "max_abs_error": error, "automated_check": "PASS", "human_signoff": "PENDING"})
    pd.DataFrame(checks).to_csv(out / "price_independent_check_3x5.csv", index=False, encoding="utf-8-sig")
    # Verify each sampled title against source text. This is format/provenance QC,
    # not a claim that a person has read and accepted the content.
    titles = pd.read_csv(out / "headline_quality_check_20.csv", keep_default_na=False)
    prior_quality_path = out / "headline_source_check_20.csv"
    prior_quality = (pd.read_csv(prior_quality_path, keep_default_na=False).set_index("hid").to_dict("index")
                     if prior_quality_path.exists() else {})
    quality = []
    for row in titles.itertuples(index=False):
        if market == "US":
            source = raw_root / "news/raw" / f"{row.ticker}.csv"
            frame = read_table(source)
            exact = ((frame.date.str[:10] == row.date) & (frame.title == row.text)).any()
            company_exact = ((frame.date.str[:10] == row.date) & (frame.title == row.text) & (frame["name"] == row.company)).any()
        else:
            source = raw_root / "news/preprocessed" / row.ticker / row.date
            exact = row.text in ["".join(json.loads(line)["text"]) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            company_exact = row.company == row.ticker
        if not exact or not company_exact:
            raise AssertionError(f"Title not found verbatim in source: {row.hid}")
        prior = prior_quality.get(row.hid, {})
        quality.append({**row._asdict(), "source_file": str(source.relative_to(ROOT)),
                        "exact_source_match": True, "company_source_match": True,
                        "human_signoff": prior.get("human_signoff", "PENDING"), "notes": prior.get("notes", "")})
    pd.DataFrame(quality).to_csv(out / "headline_source_check_20.csv", index=False, encoding="utf-8-sig")
    # Full sample price window comparison via saved date audit (no re-selection).
    with (out / "samples_tmp_audit.jsonl").open(encoding="utf-8") as handle:
        audit = {r["sid"]: r for line in handle if (r := json.loads(line))}
    for ticker, group in samples.groupby("ticker", sort=False):
        daily = prices.loc[prices.ticker == ticker].set_index("date")
        positions = [d for sid in group.sid for d in audit[sid]["price_dates"]]
        expected = daily.loc[positions, ["p_close", "p_high", "p_low"]].to_numpy(np.float32).reshape(-1, 15)
        if not np.array_equal(expected, np.stack(group.price_feat)):
            raise AssertionError(f"Exported feature windows mismatch: {ticker}")
    result.update({"prices": len(prices), "tickers": int(headlines.ticker.nunique()),
                   "temporary_samples": len(samples), "decimal_price_checks": len(checks),
                   "source_title_checks": len(quality), "human_signoff": "PENDING",
                   "formal_ready": False, "reason": "Await B relevance/P0 and C GTE; temporary cohort is for development only"})
    return result


def main():
    stats = json.loads((ROOT / "logs/data_stats.json").read_text(encoding="utf-8"))
    reports = [audit_market(m, stats[m]) for m in ("US", "CN")]
    write_json(ROOT / "logs/real_data_verification.json", reports)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
    paths = sorted(p for p in (ROOT / "artifacts").glob("*/*") if p.is_file())
    paths += [ROOT / p for p in ("logs/data_stats.json", "logs/data_download.json",
                               "logs/real_data_verification.json", "logs/cn_ticker_mapping_evidence.json", "logs/cn_news_archive.json",
                               "configs/us_data_policy.json", "docs/cn_ticker_map.json")]
    if (ROOT / "logs/headline_company_upgrade.json").exists():
        paths.append(ROOT / "logs/headline_company_upgrade.json")
    write_json(ROOT / "logs/a_prepare_manifest.json", {
        "stage": "real_prepare_not_formal", "git_commit": commit, "git_dirty": bool(dirty),
        "source": json.loads((ROOT / "logs/data_download.json").read_text(encoding="utf-8")),
        "files": [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in paths],
        "code_snapshot": [{"path": p.relative_to(ROOT).as_posix(), "sha256": sha256(p)}
                          for directory in ("data", "scripts", "models", "eval", "tests")
                          for p in sorted((ROOT / directory).glob("*.py"))],
        "market_checks": reports,
        "handoff_status": "Prepared locally; user handles transfers; B/C acceptance and human signoff pending",
    })
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
