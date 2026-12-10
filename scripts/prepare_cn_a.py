"""Read the recorded local source commit through a temporary archive; no network.

This explicitly reads COMMITTED news. Use the directory reader to include local
source modifications. No model feature is taken from processed prices.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.build_dataset import main as build, write_json


def main():
    raw = ROOT / "data/raw/CMIN-Dataset"
    prefix = "CMIN-CN/news/preprocessed"
    git = ["git", "-C", str(raw)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    provenance = json.loads((ROOT / "logs/data_download.json").read_text(encoding="utf-8"))
    if commit != provenance["commit"]:
        raise ValueError("Source checkout changed since provenance check")
    print(f"Reading local source commit {commit}; use directory mode for source edits", flush=True)
    with tempfile.TemporaryDirectory(prefix="agentpen_cn_") as temporary:
        archive = Path(temporary) / "news.tar"
        subprocess.run([*git, "archive", "--format=tar", f"--output={archive}", commit, prefix], check=True)
        digest = hashlib.sha256()
        with archive.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        write_json(ROOT / "logs/cn_news_archive.json", {
            "source_commit": commit, "source_subtree": prefix,
            "archive_bytes": archive.stat().st_size, "archive_sha256": digest.hexdigest(),
            "read_scope": "committed source snapshot; working tree edits are not included",
            "purpose": "Exact local source transport avoiding 266551 small-file opens; no processed price features",
        })
        build(["--market", "CN", "--ticker-map", str(ROOT / "docs/cn_ticker_map.json"),
               "--cn-news-archive", str(archive)])


if __name__ == "__main__":
    main()
