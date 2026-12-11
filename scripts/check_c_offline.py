"""Actual Parquet C checks with Python DNS/network operations denied."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def deny_network(event, arguments):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.sendmsg"}:
        raise PermissionError("C offline checks deny Python network/DNS operations")


def main():
    sys.addaudithook(deny_network)
    (ROOT / "logs").mkdir(exist_ok=True)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    import numpy as np
    import pandas as pd
    import pyarrow
    import pytest
    import torch
    from data.contracts import validate_complexity
    from scripts.check_interface import check
    from scripts.make_random_complexity import random_complexity
    from scripts.smoke_c import main as smoke_main
    report = {"started_utc": datetime.now(timezone.utc).isoformat(),
              "network_mode": "Python socket audit guard, HF offline, telemetry disabled",
              "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
              "pandas": pd.__version__, "pyarrow": pyarrow.__version__, "markets": {}}
    for market in ("US", "CN"):
        print(f"Checking actual {market} headlines and temporary samples...", flush=True)
        directory = ROOT / f"artifacts/{market}"
        result = check(directory, phase="headlines", sample_file="samples_tmp.parquet")
        headlines = pd.read_parquet(directory / "headlines.parquet")
        output = ROOT / f"results/RANDOM_C/{market}"
        output.mkdir(parents=True, exist_ok=True)
        target = output / "complexity.parquet"
        if target.exists():
            if not (output / "SYNTHETIC_ONLY.json").exists():
                raise ValueError("Random table exists without synthetic marker")
        else:
            (output / "SYNTHETIC_ONLY.json").write_text(json.dumps({"kind": "random_complexity", "seed": 2026}), encoding="utf-8")
            temporary = target.with_suffix(".parquet.tmp")
            random_complexity(headlines, seed=2026).to_parquet(temporary, index=False)
            os.replace(temporary, target)
        frame = pd.read_parquet(target)
        result["random_complexity"] = validate_complexity(frame, headlines)
        report["markets"][market] = result
        print(json.dumps({market: result}), flush=True)
        del frame, headlines
    print("Running repository tests offline...", flush=True)
    code = pytest.main(["-q", str(ROOT / "tests"), "--junitxml", str(ROOT / "logs/c_pytest.xml")])
    if code != 0:
        raise SystemExit(code)
    report["repository_pytest"] = "passed; counts in logs/c_pytest.xml"
    sys.argv = ["scripts/smoke_c.py", "--work-dir", str(ROOT / "results/SMOKE_C_REAL_PARQUET")]
    smoke_main()
    report.update(real_parquet_smoke="passed", formal_training=False,
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  completed_utc=datetime.now(timezone.utc).isoformat())
    destination = ROOT / "logs/c_stage1_checks.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Offline checks passed: {destination}", flush=True)


if __name__ == "__main__":
    main()
