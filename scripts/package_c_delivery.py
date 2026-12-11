"""Package verified C-3/C-4 artifacts for teammates, excluding models/raw data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.atomic_io import atomic_json


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git_commit(*paths):
    command = ["git", "-C", str(ROOT), "log", "-1", "--format=%H"]
    if paths:
        command += ["--", *paths]
    return subprocess.check_output(command, encoding="utf-8").strip()


def record_file(path):
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)}


def package(output, name, records, details):
    target = output / name
    if target.exists():
        raise FileExistsError(f"Package already exists; choose a new --output-dir: {target}")
    temporary = target.with_suffix(".partial.zip")
    if temporary.exists():
        raise FileExistsError(f"Previous partial retained: {temporary}")
    print(f"Packing {name}...", flush=True)
    internal = {**details, "files": records, "extract_at": "repository root; preserve relative paths"}
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for record in records:
            archive.write(ROOT / record["path"], record["path"])
        archive.writestr(f"deliverables/{name.removesuffix('.zip')}_manifest.json",
                         json.dumps(internal, ensure_ascii=False, indent=2))
    # Reading each stream verifies both ZIP CRC and the independently recorded SHA256.
    with zipfile.ZipFile(temporary) as archive:
        for record in records:
            with archive.open(record["path"]) as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != record["sha256"]:
                raise ValueError(f"Packaged member hash mismatch: {record['path']}")
    os.replace(temporary, target)
    result = {"file": target.relative_to(ROOT).as_posix(), "bytes": target.stat().st_size,
              "sha256": digest(target), "verified_members": len(records), "details": details}
    print(json.dumps({"package": name, "bytes": result["bytes"], "sha256": result["sha256"]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "deliverables/c_stage1")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Delivery output must remain inside this project")
    output.mkdir(parents=True, exist_ok=True)
    job = json.loads((ROOT / "logs/gte_full_job.json").read_text(encoding="utf-8-sig"))
    if job["status"] != "complete" or any(job["markets"][m]["status"] != "complete_and_validated" for m in ("US", "CN")):
        raise ValueError("Both markets must complete encoding and validation before delivery")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "code_branch": "c/caf",
              "packaging_code_commit": git_commit(),
              "encoder_code_commit": git_commit("scripts/encode_gte.py", "scripts/atomic_io.py"),
              "tasks": {"C-1": "code_and_smoke_complete", "C-2": "complete", "C-3": "complete", "C-4": "complete"},
              "formal_prediction_results": False, "packages": [], "artifacts": {}}
    for market in ("US", "CN"):
        records = []
        for expected in job["markets"][market]["files"]:
            actual = record_file(ROOT / Path(expected["path"].replace("\\", "/")))
            if actual["bytes"] != expected["bytes"] or actual["sha256"] != expected["sha256"]:
                raise ValueError(f"Completed embedding artifact changed: {actual['path']}")
            records.append(actual)
        details = {"market": market, "kind": "full_GTE_embeddings", "synthetic_only": False,
                   "identity": job["markets"][market]["metadata"]["identity"],
                   "encoder_code_commit": report["encoder_code_commit"]}
        report["artifacts"][market] = records
        report["packages"].append(package(output, f"C_{market}_embeddings.zip", records, details))
    records = []
    for market in ("US", "CN"):
        for filename in ("complexity.parquet", "SYNTHETIC_ONLY.json"):
            records.append(record_file(ROOT / f"results/RANDOM_C/{market}/{filename}"))
    report["packages"].append(package(output, "C_random_complexity.zip", records,
                                      {"kind": "C-4 integration fixtures", "synthetic_only": True,
                                       "seed": 2026, "use": "integration only; never replace B's real complexity"}))
    atomic_json(output / "C_delivery_manifest.json", report)
    atomic_json(ROOT / "docs/c_delivery_manifest.json", report)
    print(f"Delivery completed: {output}", flush=True)


if __name__ == "__main__":
    main()
