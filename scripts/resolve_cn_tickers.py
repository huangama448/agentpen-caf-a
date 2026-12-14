"""Resolve source name/code joins by exact date/volume sequences, never by names.

The named preprocessed files are used ONLY as identity evidence. All model
features and labels must still be recomputed from raw prices.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.build_dataset import read_table, write_json


def match_sequences(raw_sequences, named_sequences, minimum=20):
    index = defaultdict(set)
    for code, sequence in raw_sequences.items():
        for date, volume in sequence.items():
            if volume > 0:
                index[(date, volume)].add(code)
    mapping, evidence = {}, []
    for name, sequence in sorted(named_sequences.items()):
        candidates = None
        for date, volume in sequence.items():
            if volume <= 0:
                continue
            matches = index.get((date, volume), set())
            candidates = matches.copy() if candidates is None else candidates & matches
        if candidates is None or len(candidates) != 1:
            raise ValueError(f"{name}: expected one exact date/volume match, got {candidates}")
        code = next(iter(candidates))
        raw = raw_sequences[code]
        if not set(sequence).issubset(raw):
            raise ValueError(f"{name}: dates missing in raw series {code}")
        if any(raw[d] != v for d, v in sequence.items()):
            raise ValueError(f"{name}: nonmatching volume in {code}")
        positive = sum(v > 0 for v in sequence.values())
        if positive < minimum or code in mapping:
            raise ValueError(f"{name}: insufficient evidence or non-bijective match for {code}")
        mapping[code] = name
        evidence.append({"price_stem": code, "news_ticker": name,
                         "matched_dates": len(sequence), "positive_volume_dates": positive,
                         "first_date": min(sequence), "last_date": max(sequence)})
    return mapping, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw/CMIN-Dataset")
    args = parser.parse_args()
    root = args.raw_root / "CMIN-CN"
    raw, named, files = {}, {}, []
    for path in sorted((root / "price/raw").glob("*.csv")):
        frame = read_table(path)
        if frame.Date.duplicated().any():
            raise ValueError(f"Duplicate dates: {path}")
        raw[path.stem] = {d: int(v) for d, v in zip(frame.Date, frame.Volume)}
        files.append(path)
    for path in sorted((root / "price/preprocessed").glob("*.txt")):
        frame = pd.read_csv(path, sep="\t", header=None, dtype=str)
        if frame.shape[1] != 7 or frame[0].duplicated().any():
            raise ValueError(f"Unexpected source identity file: {path}")
        named[path.stem] = {d: int(v) for d, v in zip(frame[0], frame[6])}
        files.append(path)
    news = {p.name for p in (root / "news/preprocessed").iterdir() if p.is_dir()}
    if news != set(named):
        raise ValueError("Named price/news ticker coverage mismatch")
    mapping, evidence = match_sequences(raw, named)
    if set(mapping) != set(raw):
        raise ValueError("Raw price files not in complete bijection")
    write_json(ROOT / "docs/cn_ticker_map.json", mapping)
    write_json(ROOT / "logs/cn_ticker_mapping_evidence.json", {
        "method": "exact date/volume equality on every named price date; unique bijection; at least 20 positive-volume dates",
        "used_processed_features_for_model": False,
        "matches": evidence,
        "source_sha256": {str(p.relative_to(args.raw_root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    })
    print(f"Resolved {len(mapping)} unique CN ticker mappings; evidence in logs/cn_ticker_mapping_evidence.json")


if __name__ == "__main__":
    main()
