# Codex 辅助编写，按阶段串联 C 的命令并保留原始日志。人工复核见 README_C。
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd
from scripts.build_gte_manifest import (
    MODELS,
    read,
    headline_fingerprint,
    require,
    validate_headlines,
    ROOT,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=["subset", "full"], default="subset")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--artifact-root", type=Path)
    p.add_argument("--stage", choices=["gte", "train", "all"], default="all")
    p.add_argument("--b4", type=Path, default=Path("incoming/B4"))
    a = p.parse_args()
    require(Path.cwd().resolve() == ROOT, "run from the repository root")
    root = a.run
    root.mkdir(parents=True, exist_ok=True)
    art = a.artifact_root or Path("artifacts_subset" if a.scope == "subset" else "artifacts")
    log = root / ("terminal_" + str(time.time_ns()) + ".txt")

    def call(module, *args):
        cmd = [sys.executable, "-u", "-m", module, *map(str, args)]
        with log.open("a", encoding="utf8") as f:
            print(cmd, file=f, flush=True)
            start = time.monotonic()
            with subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf8",
                errors="replace",
                env={**os.environ, "PYTHONIOENCODING": "utf8"},
            ) as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    print(line, file=f, end="", flush=True)
                rc = child.wait()
            print("exit", rc, "seconds", time.monotonic() - start, file=f)
            if rc:
                raise SystemExit(rc)

    manifest = root / "gte_manifest.json"
    if a.stage != "train":
        meta = read(art / "manifest.json")
        require(meta["scope"] == a.scope and meta["version"], "A version/scope")
        for m, (name, rev) in MODELS.items():
            h = pd.read_parquet(art / m / "headlines.parquet")
            validate_headlines(h)
            require(
                headline_fingerprint(h) == meta["markets"][m]["headline_hid_text_sha256"],
                "A fingerprint " + m,
            )
            call(
                "scripts.encode_gte",
                "--artifact-root",
                art,
                "--market",
                m,
                "--model",
                name,
                "--revision",
                rev,
                "--batch-size",
                32,
                "--max-length",
                512,
                "--dtype",
                "float16",
                "--device",
                a.device,
                "--model-dtype",
                "float16" if a.device == "cuda" else "float32",
            )
        if not manifest.exists():
            call(
                "scripts.build_gte_manifest",
                "--artifact-root",
                art,
                "--output",
                manifest,
                "--recheck",
                a.device,
            )
        else:
            from scripts.build_gte_manifest import verify

            for m in MODELS:
                verify(art, m, read(manifest))
        if a.stage == "gte":
            return
    base = ["--scope", a.scope, "--artifact-root", art]
    train = base + ["--device", a.device, "--config", "configs/c_main.json"]
    main = root / "main"
    call("scripts.run_c7", *train, "--manifest", manifest, "--output-root", root / "C7")
    queue = train + ["--output-root", main, "--c7-root", root / "C7"]
    call("scripts.prepare_b4_reference", *base, "--input", a.b4, "--output", main / "reference")
    for extra in ([["--models", "B2", "CAF"], []] if a.scope == "subset" else [[]]):
        call("scripts.run_local_queue", *queue, *extra, "--dry-run")
        call("scripts.run_local_queue", *queue, *extra)
        call("scripts.local_report", *base, "--root", main)


if __name__ == "__main__":
    main()
