"""Validate A/B/C handoffs against docs/interfaces.md; does not mutate inputs."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from data.contracts import validate_complexity, validate_embeddings, validate_headlines


def check(market_dir, phase="all", complexity_file="complexity.parquet", sample_file=None):
    market_dir = Path(market_dir)
    headlines = pd.read_parquet(market_dir / "headlines.parquet")
    report = {"headlines": validate_headlines(headlines)}
    if phase in ("complexity", "all"):
        table = pd.read_parquet(market_dir / complexity_file)
        report["complexity"] = validate_complexity(table, headlines, "rho0" in complexity_file)
    if phase in ("embeddings", "all"):
        report["embeddings"] = validate_embeddings(market_dir / "emb", headlines)
    if sample_file:
        from data.c_dataset import validate_samples
        samples = pd.read_parquet(market_dir / sample_file)
        validate_samples(samples, headlines)
        report["samples"] = {"rows": len(samples)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["US", "CN"], required=True)
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--phase", choices=["headlines", "complexity", "embeddings", "all"], default="all")
    parser.add_argument("--complexity-file", default="complexity.parquet")
    parser.add_argument("--sample-file")
    args = parser.parse_args()
    try:
        report = check(args.artifact_root / args.market, args.phase, args.complexity_file, args.sample_file)
    except (ValueError, AssertionError, FileNotFoundError) as error:
        parser.exit(2, f"Interface check FAILED: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
