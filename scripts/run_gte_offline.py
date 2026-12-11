"""Sequential, resumable C-3 job; uses local model files and publishes a manifest."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_status(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main():
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    # OS releases this lock even if the process is interrupted; resumptions are safe.
    lock = (logs / "gte_full_job.lock").open("a+b")
    lock.seek(0, 2)
    if lock.tell() == 0:
        lock.write(b"0")
        lock.flush()
    lock.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(HF_HOME=str(ROOT / "artifacts/hf_cache"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_XET="1", PYTHONIOENCODING="utf-8")
    status_file = logs / "gte_full_job.json"
    status = {"pid": os.getpid(), "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "network": "local-files-only; HF offline", "markets": {}, "formal_training": False}
    started = time.perf_counter()
    write_status(status_file, status)
    try:
        for market in ("US", "CN"):
            status["active_market"] = market
            write_status(status_file, status)
            print(f"Starting full GTE {market}", flush=True)
            subprocess.run([sys.executable, "-X", "utf8", "-u", "scripts/encode_gte.py", "--market", market,
                            "--device", "cuda", "--model-dtype", "float16", "--batch-size", "32",
                            "--local-files-only"], cwd=ROOT, check=True)
            subprocess.run([sys.executable, "-X", "utf8", "scripts/check_interface.py", "--market", market,
                            "--phase", "embeddings"], cwd=ROOT, check=True)
            directory = ROOT / f"artifacts/{market}/emb"
            meta = json.loads((directory / "gte_meta.json").read_text(encoding="utf-8"))
            files = []
            for name in ("gte.npy", "hid_index.json", "gte_meta.json"):
                path = directory / name
                with path.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                files.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": digest})
            status["markets"][market] = {"status": "complete_and_validated", "metadata": meta, "files": files}
            write_status(status_file, status)
        status.update(status="complete", active_market=None, elapsed_seconds=time.perf_counter() - started,
                      completed_utc=datetime.now(timezone.utc).isoformat())
        print("Both full GTE matrices completed and validated.", flush=True)
    except BaseException as error:
        status.update(status="failed_or_interrupted", error=f"{type(error).__name__}: {error}",
                      elapsed_seconds=time.perf_counter() - started)
        raise
    finally:
        write_status(status_file, status)
        lock.close()


if __name__ == "__main__":
    main()
