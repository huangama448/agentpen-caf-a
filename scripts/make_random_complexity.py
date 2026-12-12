"""C-4: random signals for integration only, with an unavoidable synthetic marker."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from data.contracts import COMPLEXITY_COLUMNS, validate_complexity, validate_ids


def random_complexity(headlines, seed=2026, rho=.05):
    validate_ids(headlines, "headlines")
    rng = np.random.default_rng(seed)
    n = len(headlines)
    frame = pd.DataFrame({"hid": headlines.hid.to_numpy(), "relevance": rng.integers(0, 11, n, dtype=np.int32)})
    for col in ("s_hat_P", "s_hat_Q", "d_hat"):
        frame[col] = rng.random(n).astype(np.float32)
    p = rng.dirichlet([1, 1, 1], n).astype(np.float32)
    for i, name in enumerate(("p0_up", "p0_down", "p0_unc")):
        frame[name] = p[:, i]
    called = (rng.random(n) < rho).astype(np.int8)
    q = p.copy()
    q[called == 1] = np.eye(3, dtype=np.float32)[rng.integers(0, 3, int(called.sum()))]
    frame["called"] = called
    for i, name in enumerate(("q1_up", "q1_down", "q1_unc")):
        frame[name] = q[:, i]
    frame["source"] = "probe"
    frame = frame[COMPLEXITY_COLUMNS]
    validate_complexity(frame, headlines)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headlines", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Separate fixture directory, never the real market directory")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.output_dir.resolve() == args.headlines.resolve().parent:
        parser.error("Random tables must not be written into a real headline workspace")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "complexity.parquet"
    if target.exists():
        parser.error("Output already exists; choose a new fixture directory")
    headline = pd.read_parquet(args.headlines)
    (args.output_dir / "SYNTHETIC_ONLY.json").write_text(json.dumps({"kind": "random_complexity", "seed": args.seed}), encoding="utf-8")
    random_complexity(headline, args.seed).to_parquet(target, index=False)
    print(target)


if __name__ == "__main__":
    main()
