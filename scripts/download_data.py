"""Download the exact CMIN source specified by scheme 5.1; record provenance."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/BigRoddy/CMIN-Dataset.git"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT / "data/raw/CMIN-Dataset")
    args = parser.parse_args()
    destination = args.destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        subprocess.run(["git", "clone", URL, str(destination)], check=True)
    expected = [destination / f"CMIN-{m}" / kind for m in ("US", "CN") for kind in ("news", "price")]
    if any(not p.is_dir() for p in expected) or not (destination / "LICENSE").is_file():
        raise SystemExit("Incomplete checkout: both markets, news/price and LICENSE are required")
    is_checkout = (destination / ".git").exists()
    commit = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip() if is_checkout else None
    license_text = (destination / "LICENSE").read_text(encoding="utf-8")
    if "MIT License" not in license_text:
        raise SystemExit("Unexpected license; inspect source before using")
    provenance = {"url": URL, "commit": commit, "license": "MIT", "destination": str(destination),
                  "method": "git_checkout" if is_checkout else "user_supplied_archive_commit_not_verified"}
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs/data_download.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, ensure_ascii=False))


if __name__ == "__main__":
    main()
