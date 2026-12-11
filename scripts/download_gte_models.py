"""Download only the two official GTE models; never reads or uploads headlines."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"US": "thenlper/gte-large", "CN": "thenlper/gte-large-zh"}
# Publisher's official model.safetensors pointer pages, checked 2026-12-11.
WEIGHT_SHA256 = {
    "US": "4b13b8593311201737b0acaa24f33c39e2d07953e5ba13fc6ff0c6242d13e1b5",
    "CN": "b76b3c6111f02e4e0fab4a620fff21531d364b3e09de536df12ed9d8c75dfb34",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["US", "CN", "both"], default="both")
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--mirror", action="store_true", help="Use third-party hf-mirror.com without account credentials")
    args = parser.parse_args()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    os.environ["HF_HOME"] = str(ROOT / "artifacts/hf_cache")
    os.environ["HF_HUB_OFFLINE"] = "0"
    endpoint = "https://hf-mirror.com" if args.mirror else "https://huggingface.co"
    os.environ["HF_ENDPOINT"] = endpoint
    if args.no_proxy:
        os.environ["NO_PROXY"] = "*"
    from huggingface_hub import snapshot_download
    markets = list(MODELS) if args.market == "both" else [args.market]
    destination = ROOT / "logs/gte_model_cache.json"
    report = json.loads(destination.read_text(encoding="utf-8")) if destination.exists() else {}
    for market in markets:
        print(f"Downloading GTE for {market}: {MODELS[market]} via {endpoint}", flush=True)
        path = Path(snapshot_download(repo_id=MODELS[market], revision="main", max_workers=2, token=False,
                                     allow_patterns=["config.json", "model.safetensors", "model.safetensors.index.json",
                                                     "model-*.safetensors", "tokenizer.json", "tokenizer_config.json",
                                                     "special_tokens_map.json", "vocab.txt", "added_tokens.json"]))
        weight = path / "model.safetensors"
        if not weight.exists():
            raise RuntimeError(f"No expected safetensors weight downloaded for {market}")
        print(f"Checking {market} weights against publisher SHA256...", flush=True)
        with weight.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != WEIGHT_SHA256[market]:
            raise ValueError(f"{market} weight hash differs from the official publisher; do not encode with this file")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if config.get("hidden_size") != 1024:
            raise ValueError("Expected 1024-dimensional GTE")
        report[market] = {"model": MODELS[market], "snapshot": str(path), "revision": path.name,
                          "hidden_size": 1024, "status": "downloaded_not_encoded",
                          "endpoint": endpoint, "weight_sha256": digest,
                          "official_weight_source": f"https://huggingface.co/{MODELS[market]}/blob/main/model.safetensors"}
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{market} cache ready", flush=True)
    print("GTE model downloads completed. No headline data was read.", flush=True)


if __name__ == "__main__":
    main()
