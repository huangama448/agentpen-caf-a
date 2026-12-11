"""Verify C release assets and reassemble the CN ZIP. Uses Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def restore(directory):
    manifest = json.loads((directory / "C_release_assets.json").read_text(encoding="utf-8"))
    for item in manifest["assets"]:
        path = directory / item["name"]
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Asset checksum mismatch: {path.name}")
        print(f"Verified {path.name}", flush=True)
    original = manifest["reassemble"]
    target = directory / original["name"]
    if target.exists():
        if target.stat().st_size == original["bytes"] and sha256(target) == original["sha256"]:
            print(f"Already restored and verified: {target}")
            return
        raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    temporary = target.with_suffix(".zip.assembling")
    with temporary.open("xb") as output:
        for name in original["parts"]:
            with (directory / name).open("rb") as source:
                while block := source.read(8 * 1024 * 1024):
                    output.write(block)
    if temporary.stat().st_size != original["bytes"] or sha256(temporary) != original["sha256"]:
        raise ValueError(f"Restored ZIP checksum mismatch; retained {temporary}")
    temporary.rename(target)
    print(f"Restored and verified: {target}")
    print("Extract the US, CN and random complexity ZIPs at repository root.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    restore(parser.parse_args().directory.resolve())
