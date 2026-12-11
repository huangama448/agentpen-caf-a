"""Prepare checksum-verified Release assets, splitting CN below 2 GiB per asset."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "deliverables/c_stage1"
OUTPUT = ROOT / "deliverables/c_github_release"
PART_BYTES = 1_500_000_000


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    delivery = json.loads((SOURCE / "C_delivery_manifest.json").read_text(encoding="utf-8"))
    manifest = {"assets": [], "formal_prediction_results": False}
    for item in delivery["packages"]:
        source = ROOT / item["file"]
        if source.stat().st_size != item["bytes"] or digest(source) != item["sha256"]:
            raise ValueError(f"Source package checksum mismatch: {source}")
        print(f"Verified source {source.name}", flush=True)
        if source.name != "C_CN_embeddings.zip":
            target = OUTPUT / source.name
            if not target.exists():
                shutil.copyfile(source, target)
            if target.stat().st_size != item["bytes"] or digest(target) != item["sha256"]:
                raise ValueError(f"Copied package checksum mismatch: {target}")
            manifest["assets"].append({"name": target.name, "bytes": item["bytes"], "sha256": item["sha256"]})
            continue
        parts = []
        combined = hashlib.sha256()
        with source.open("rb") as reader:
            for index in range((item["bytes"] + PART_BYTES - 1) // PART_BYTES):
                name = f"{source.name}.part{index + 1:02d}"
                target = OUTPUT / name
                expected_length = min(PART_BYTES, item["bytes"] - index * PART_BYTES)
                temporary = target.with_suffix(target.suffix + ".partial")
                part_hash = hashlib.sha256()
                with temporary.open("xb") as writer:
                    remaining = expected_length
                    while remaining:
                        block = reader.read(min(8 * 1024 * 1024, remaining))
                        if not block:
                            raise ValueError("Unexpected end of CN ZIP")
                        writer.write(block)
                        part_hash.update(block)
                        combined.update(block)
                        remaining -= len(block)
                if digest(temporary) != part_hash.hexdigest():
                    raise ValueError(f"Part checksum mismatch: {name}")
                if target.exists():
                    if target.stat().st_size != expected_length or digest(target) != part_hash.hexdigest():
                        raise FileExistsError(f"Existing part differs: {target}")
                    temporary.unlink()
                else:
                    temporary.rename(target)
                parts.append(name)
                manifest["assets"].append({"name": name, "bytes": expected_length, "sha256": part_hash.hexdigest()})
                print(f"Verified part {name}", flush=True)
        if combined.hexdigest() != item["sha256"]:
            raise ValueError("Combined CN part checksum mismatch")
        manifest["reassemble"] = {"name": source.name, "bytes": item["bytes"], "sha256": item["sha256"], "parts": parts}
    for source in (SOURCE / "C_delivery_manifest.json", ROOT / "scripts/restore_c_release.py", ROOT / "docs/release_C_stage1.md"):
        target = OUTPUT / source.name
        shutil.copyfile(source, target)
        manifest["assets"].append({"name": target.name, "bytes": target.stat().st_size, "sha256": digest(target)})
    (OUTPUT / "C_release_assets.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Release assets ready: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
