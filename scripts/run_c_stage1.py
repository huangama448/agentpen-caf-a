"""Run C-1/C-2 checks, C-4 real-Parquet fixtures, and C-3 actual GTE encoding."""
from __future__ import annotations

import argparse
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
    import torch
    if not args.skip_encoding and not torch.cuda.is_available():
        raise RuntimeError("GPU encoding requires CUDA PyTorch. Run scripts/setup_c_windows.ps1 first.")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HOME"] = str(ROOT / "artifacts/hf_cache")
    os.environ["PYTHONIOENCODING"] = "utf-8"
    execute("scripts/check_c_offline.py")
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
