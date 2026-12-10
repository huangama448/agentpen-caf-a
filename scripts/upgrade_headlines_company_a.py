"""Add B's company field to existing real artifacts without changing any core IDs.

US is matched against the complete original cleaning result, including raw name;
CN uses its source stock short name. Prices and sample files are never rewritten.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.build_dataset import (HEADLINE_CORE_COLUMNS, HEADLINE_SCHEMA, clean_headlines,
                                validate_headlines, write_json)
from scripts.audit_real_data_a import sha256


def main():
    stats_path = ROOT / "logs/data_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    policy = json.loads((ROOT / "configs/us_data_policy.json").read_text(encoding="utf-8"))
    staged, reports, protected = {}, [], {}
    for market in ("US", "CN"):
        out = ROOT / "artifacts" / market
        for path in [out / "prices.parquet", *out.glob("samples*.parquet"), *out.glob("samples*_audit.jsonl")]:
            protected[path] = sha256(path)
        old = pd.read_parquet(out / "headlines.parquet")
        if market == "US":
            print("[US] Reading original raw name values and checking all existing IDs", flush=True)
            new, source_stats = clean_headlines(ROOT / "data/raw/CMIN-Dataset/CMIN-US", "US",
                                                set(policy["exclude_news_tickers"]))
            for key, value in stats[market]["headlines"].items():
                if key != "company_source" and source_stats.get(key) != value:
                    raise ValueError(f"US source/cleaning statistics changed: {key}")
            stats[market]["headlines"] = source_stats
        else:
            new = old[HEADLINE_CORE_COLUMNS].copy()
            new["company"] = new["ticker"]
            stats[market]["headlines"]["company_source"] = "source stock short name (ticker)"
        # Fail before touching either market if any original field has changed.
        pd.testing.assert_frame_equal(old[HEADLINE_CORE_COLUMNS], new[HEADLINE_CORE_COLUMNS])
        validate_headlines(new, market)
        staged[market] = new
        reports.append({"market": market, "rows": len(new), "columns": list(new),
                        "company_source": stats[market]["headlines"]["company_source"],
                        "unique_companies": int(new.company.nunique()), "company_missing": 0,
                        "core_columns_unchanged": True, "hid_order_unchanged": True,
                        "old_headlines_sha256": sha256(out / "headlines.parquet")})
    backup = ROOT / "logs" / ("company_upgrade_backup_" + uuid4().hex[:12])
    backup.mkdir(parents=True)
    shutil.copy2(stats_path, backup / "data_stats.json")
    for market, new in staged.items():
        directory = backup / market
        directory.mkdir()
        out = ROOT / "artifacts" / market
        shutil.copy2(out / "headlines.parquet", directory / "headlines.parquet")
        for csv in out.glob("headline*check*.csv"):
            shutil.copy2(csv, directory / csv.name)
        pq.write_table(pa.Table.from_pandas(new, schema=HEADLINE_SCHEMA, preserve_index=False),
                       directory / "headlines_company_staged.parquet")
    replaced = []
    try:
        for market, new in staged.items():
            out = ROOT / "artifacts" / market
            os.replace(backup / market / "headlines_company_staged.parquet", out / "headlines.parquet")
            replaced.append(market)
            companies = new.set_index("hid")["company"]
            for csv in out.glob("headline*check*.csv"):
                review = pd.read_csv(csv, keep_default_na=False)
                review["company"] = review.hid.map(companies)
                if review.company.isna().any():
                    raise ValueError(f"Review CSV has unknown IDs: {csv}")
                review.to_csv(csv, index=False, encoding="utf-8-sig")
            stats[market]["headline_content_sha256"] = sha256(out / "headlines.parquet")
            stats[market]["headline_schema_version"] = "1.1_company"
            stats[market]["rules"]["headline_split"] = "by original headline calendar date, not mapped trading day or sample target"
        for path, digest in protected.items():
            if sha256(path) != digest:
                raise ValueError(f"Protected price/sample file changed: {path}")
        write_json(stats_path, stats)
    except Exception:
        for market in replaced:
            out = ROOT / "artifacts" / market
            shutil.copy2(backup / market / "headlines.parquet", out / "headlines.parquet")
            for csv in (backup / market).glob("*.csv"):
                shutil.copy2(csv, out / csv.name)
        shutil.copy2(backup / "data_stats.json", stats_path)
        raise
    for report in reports:
        report["new_headlines_sha256"] = stats[report["market"]]["headline_content_sha256"]
    write_json(ROOT / "logs/headline_company_upgrade.json", {
        "schema_version": "1.1_company", "time_utc": datetime.now(timezone.utc).isoformat(),
        "markets": reports, "backup_directory": backup.relative_to(ROOT).as_posix(),
        "protected_files_sha256_unchanged": {p.relative_to(ROOT).as_posix(): d for p, d in protected.items()},
        "cache_note": "IDs/text/order are unchanged. C text-only embeddings remain aligned; B prompts using company must use the new company values.",
    })
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
