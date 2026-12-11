"""Receive A's two ZIPs without overwriting repository code or changing IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def receive(package, market, destination):
    package, destination = Path(package), Path(destination).resolve()
    with zipfile.ZipFile(package) as archive:
        members = archive.namelist()
        if len(members) != len(set(members)):
            raise ValueError("Duplicate archive paths")
        for name in members:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or ":" in name or "\\" in name:
                raise ValueError(f"Unsafe archive path: {name}")
        manifest_name = f"deliverables/A_prepare_{market}_manifest.json"
        manifest = json.loads(archive.read(manifest_name))
        if manifest["market"] != market or manifest["headline_schema_version"] != "1.1_company":
            raise ValueError("Expected matching market and company v1.1 schema")
        listed = {record["path"]: record for record in manifest["files"]}
        if set(listed) | {manifest_name} != {name for name in members if not name.endswith("/")}:
            raise ValueError("Manifest does not cover exactly the package files")
        # Verify every file before extracting anything. Repository docs/code stay untouched.
        for name, record in listed.items():
            info = archive.getinfo(name)
            with archive.open(name) as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if info.file_size != record["bytes"] or digest != record["sha256"]:
                raise ValueError(f"Package checksum mismatch: {name}")
        selected = [name for name in listed if name.startswith(f"artifacts/{market}/")]
        required = {f"artifacts/{market}/{name}" for name in ("headlines.parquet", "samples_tmp.parquet", "prices.parquet")}
        if not required.issubset(selected):
            raise ValueError("Missing required A prepare files")
        for name in selected:
            target = (destination / name).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Extraction escaped destination")
            if target.exists():
                if sha256_file(target) != listed[name]["sha256"]:
                    raise ValueError(f"Existing file differs; refusing overwrite: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".receive.tmp")
            with archive.open(name) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            os.replace(temporary, target)
        record = {"market": market, "package": package.name, "package_sha256": sha256_file(package),
                  "source": manifest["source"], "stage": manifest["stage"],
                  "all_package_files_verified": len(listed),
                  "received": [listed[name] for name in selected], "formal_samples": False}
        logs = destination / "logs"
        logs.mkdir(exist_ok=True)
        (logs / f"a_received_C_{market}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=ROOT.parent)
    parser.add_argument("--destination", type=Path, default=ROOT)
    args = parser.parse_args()
    for market in ("US", "CN"):
        packages = sorted(args.package_dir.glob(f"A_prepare_{market}*.zip"))
        if len(packages) != 1:
            parser.error(f"Expected exactly one A_prepare_{market} ZIP, found {len(packages)}")
        record = receive(packages[0], market, args.destination)
        print(json.dumps({k: record[k] for k in ("market", "package", "package_sha256", "all_package_files_verified")}), flush=True)


if __name__ == "__main__":
    main()
