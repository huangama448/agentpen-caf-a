"""Lossless local compatibility copies for Arrow 19.0.0 (apache/arrow#45283).

Downloaded packages and original tables are preserved. No values are repaired.
Only B-manifest-listed tables are eligible; every column/dtype/value is compared.
"""
import hashlib
import json
import shutil
from pathlib import Path

import fastparquet
import pandas as pd
import pyarrow
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    incoming = ROOT / "deliverables/incoming/B_v2"
    manifest = json.loads((incoming / "B_handoff_manifest.json").read_text(encoding="utf-8"))
    report_path = ROOT / "logs/b_parquet_compatibility.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {
        "reason": "Arrow 19.0.0 repetition-level histogram validation bug; apache/arrow#45283",
        "reader": f"fastparquet {fastparquet.__version__}", "writer": f"pyarrow {pyarrow.__version__}", "files": []}
    done = {item["path"]: item for item in report["files"]}
    for package in manifest["packages"]:
        for item in package["members"]:
            name = item["path"]
            if not name.endswith(".parquet"):
                continue
            path = ROOT / name
            backup = incoming / "original_tables" / name
            if name in done:
                if sha256(path) != done[name]["local_sha256"] or sha256(backup) != item["sha256"]:
                    raise ValueError(f"Previously normalized data changed: {name}")
                continue
            if sha256(path) != item["sha256"]:
                raise ValueError(f"Input is not the verified B-v2 original: {name}")
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.exists():
                if sha256(backup) != item["sha256"]:
                    raise ValueError(f"Original backup differs: {backup}")
            else:
                shutil.copyfile(path, backup)
            frame = pd.read_parquet(backup, engine="fastparquet")
            temporary = path.with_suffix(".compat.parquet")
            frame.to_parquet(temporary, engine="pyarrow", index=False)
            observed = pd.read_parquet(temporary, engine="pyarrow")
            assert_frame_equal(frame, observed, check_exact=True, check_dtype=True)
            temporary.replace(path)
            report["files"].append({"path": name, "original_path": backup.relative_to(ROOT).as_posix(),
                                    "original_sha256": item["sha256"], "local_sha256": sha256(path),
                                    "rows": len(frame), "all_columns_exactly_equal": True})
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Lossless compatibility copy: {name} ({len(frame):,} rows)", flush=True)


if __name__ == "__main__":
    main()
