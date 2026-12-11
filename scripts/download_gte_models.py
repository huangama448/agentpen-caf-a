"""Download only the two official GTE models; never reads or uploads headlines."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"US": "thenlper/gte-large", "CN": "thenlper/gte-large-zh"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["US", "CN", "both"], default="both")
    parser.add_argument("--no-proxy", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    os.environ["HF_HOME"] = str(ROOT / "artifacts/hf_cache")
    os.environ["HF_HUB_OFFLINE"] = "0"
    if args.no_proxy:
        os.environ["NO_PROXY"] = "*"
    from huggingface_hub import snapshot_download
    markets = list(MODELS) if args.market == "both" else [args.market]
    destination = ROOT / "logs/gte_model_cache.json"
    report = json.loads(destination.read_text(encoding="utf-8")) if destination.exists() else {}
    for market in markets:
        print(f"Downloading official GTE for {market}: {MODELS[market]}", flush=True)
        path = Path(snapshot_download(repo_id=MODELS[market], revision="main", max_workers=2,
                                     allow_patterns=["config.json", "model.safetensors", "model.safetensors.index.json",
                                                     "model-*.safetensors", "tokenizer.json", "tokenizer_config.json",
                                                     "special_tokens_map.json", "vocab.txt", "added_tokens.json"]))
        if not list(path.glob("*.safetensors")):
            raise RuntimeError(f"No safetensors weights downloaded for {market}")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if config.get("hidden_size") != 1024:
            raise ValueError("Expected 1024-dimensional GTE")
        report[market] = {"model": MODELS[market], "snapshot": str(path), "revision": path.name,
                          "hidden_size": 1024, "status": "downloaded_not_encoded"}
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{market} cache ready", flush=True)
    print("GTE model downloads completed. No headline data was read.", flush=True)


if __name__ == "__main__":
    main()
