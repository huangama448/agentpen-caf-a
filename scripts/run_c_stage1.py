"""Run C-1/C-2 checks, C-4 real-Parquet fixtures, and C-3 actual GTE encoding."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def execute(*arguments):
    subprocess.run([sys.executable, "-X", "utf8", *map(str, arguments)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--benchmark-count", type=int, default=1000)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--skip-encoding", action="store_true")
    args = parser.parse_args()
    import pandas as pd
    import pyarrow
    import torch
    if not args.skip_encoding and not torch.cuda.is_available():
        raise RuntimeError("GPU encoding requires CUDA PyTorch. Run scripts/setup_c_windows.ps1 first.")
    sys.path.insert(0, str(ROOT))
    from data.contracts import validate_complexity
    from scripts.make_random_complexity import random_complexity
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HOME"] = str(ROOT / "artifacts/hf_cache")
    os.environ["PYTHONIOENCODING"] = "utf-8"
    reports = {}
    for market in ("US", "CN"):
        execute("scripts/check_interface.py", "--market", market, "--phase", "headlines",
                "--sample-file", "samples_tmp.parquet")
        headlines = pd.read_parquet(ROOT / f"artifacts/{market}/headlines.parquet")
        destination = ROOT / f"results/RANDOM_C/{market}"
        target = destination / "complexity.parquet"
        if target.exists():
            if not (destination / "SYNTHETIC_ONLY.json").exists():
                raise ValueError("Existing random fixture lacks synthetic marker")
            frame = pd.read_parquet(target)
        else:
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "SYNTHETIC_ONLY.json").write_text(json.dumps({"kind": "random_complexity", "seed": 2026}), encoding="utf-8")
            frame = random_complexity(headlines, seed=2026)
            temporary = target.with_suffix(".parquet.tmp")
            frame.to_parquet(temporary, index=False)
            os.replace(temporary, target)
            frame = pd.read_parquet(target)
        reports[market] = validate_complexity(frame, headlines)
        del frame, headlines
    execute("-m", "unittest", "discover", "-s", "tests", "-p", "test_c_core.py", "-v")
    execute("scripts/smoke_c.py", "--work-dir", "results/SMOKE_C_REAL_PARQUET")
    receipt = {"python": sys.version, "torch": torch.__version__, "pandas": pd.__version__,
               "pyarrow": pyarrow.__version__, "random_complexity": reports,
               "real_parquet_smoke": "passed", "formal_training": False,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    destination = ROOT / "logs/c_stage1_checks.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if args.skip_encoding:
        return
    for market in ("US", "CN"):
        options = ["scripts/encode_gte.py", "--market", market, "--device", "cuda",
                   "--batch-size", args.batch_size, "--model-dtype", "float16"]
        execute(*options, "--benchmark-only", "--benchmark-count", args.benchmark_count)
        if not args.benchmark_only:
            execute(*options)
            execute("scripts/check_interface.py", "--market", market, "--phase", "embeddings")


if __name__ == "__main__":
    main()
