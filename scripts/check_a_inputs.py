"""A's preflight; does not replace C's final scripts/check_interface.py."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data.build_dataset import (HEADLINE_SCHEMA, SAMPLE_SCHEMA, check_no_leak,
                                validate_headlines, validate_p0, validate_relevance)


def check(market: str, root: Path, phase: str):
    out = root / market
    required = ["headlines.parquet", "prices.parquet", "samples_tmp.parquet"]
    if phase in {"formal", "train"}:
        required += ["samples.parquet"]
    if phase == "train":
        required += ["emb/gte.npy", "emb/hid_index.json"]
    missing = [str(out / p) for p in required if not (out / p).exists()]
    if missing:
        return {"market": market, "phase": phase, "ok": False, "missing": missing}
    headlines = pd.read_parquet(out / "headlines.parquet")
    validate_headlines(headlines, market)
    if not pq.read_schema(out / "headlines.parquet").remove_metadata().equals(HEADLINE_SCHEMA):
        raise ValueError("Headline Parquet types must be strings")
    sample_reports = []
    for name in ("samples_tmp.parquet", "samples.parquet", "samples_b3.parquet", "samples_b5.parquet"):
        path = out / name
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        if list(frame) != SAMPLE_SCHEMA.names or not pq.read_schema(path).remove_metadata().equals(SAMPLE_SCHEMA):
            raise ValueError(f"Sample schema mismatch: {path}")
        audit_path = path.with_name(path.stem + "_audit.jsonl")
        audits = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
        check_no_leak(frame, headlines, audits)
        sample_reports.append({"file": name, "rows": len(frame), "hids_list_size": 10, "mask_list_size": 10})
    if phase == "train":
        index = json.loads((out / "emb/hid_index.json").read_text(encoding="utf-8"))
        values = np.load(out / "emb/gte.npy", mmap_mode="r")
        if set(index) != set(headlines.hid) or values.shape != (len(headlines), 1024):
            raise ValueError("C's GTE files do not match complete headline IDs/1024 dimensions")
    return {"market": market, "phase": phase, "ok": True, "headlines": len(headlines),
            "headline_columns": list(headlines), "company_missing": 0,
            "split_by_headline_date": True, "samples": sample_reports,
            "formal_samples_available": (out / "samples.parquet").exists()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["US", "CN", "all"], default="all")
    parser.add_argument("--phase", choices=["prepare", "formal", "train"], default="prepare")
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    reports = [check(m, args.artifact_root, args.phase) for m in ([args.market] if args.market != "all" else ["US", "CN"])]
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    if not all(report["ok"] for report in reports):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
