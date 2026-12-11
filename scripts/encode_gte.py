"""C-3 full-headline GTE encoder: bounded batches, atomic completion, resumable."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from data.contracts import validate_embeddings, validate_headlines


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def headline_fingerprint(frame):
    h = hashlib.sha256()
    for hid, text in zip(frame.hid, frame.text):
        h.update(json.dumps([hid, text], ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def encode_all(headlines, output, encode, identity, batch_size=32, dtype="float16"):
    validate_headlines(headlines)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    identity = {**identity, "headline_hid_text_sha256": headline_fingerprint(headlines),
                "rows": len(headlines), "dimension": 1024, "dtype": dtype}
    final, partial = output / "gte.npy", output / "gte.partial.npy"
    progress_file, meta_file = output / "gte_progress.json", output / "gte_meta.json"
    if final.exists():
        if not meta_file.exists() or json.loads(meta_file.read_text(encoding="utf-8"))["identity"] != identity:
            raise ValueError("Existing GTE cache has different identity; use a new output directory")
        validate_embeddings(output, headlines)
        return json.loads(meta_file.read_text(encoding="utf-8"))
    completed, elapsed = 0, 0.
    if progress_file.exists():
        progress = json.loads(progress_file.read_text(encoding="utf-8"))
        if progress["identity"] != identity:
            raise ValueError("Resume identity differs: hid/text/order/model/pooling/dtype changed")
        completed, elapsed = int(progress["completed_rows"]), float(progress["elapsed_seconds"])
        if not partial.exists():
            raise ValueError("Resume metadata exists without partial matrix")
        matrix = np.lib.format.open_memmap(partial, mode="r+")
        if matrix.shape != (len(headlines), 1024) or str(matrix.dtype) != dtype:
            raise ValueError("Partial embedding shape/dtype mismatch")
    else:
        if partial.exists():
            raise ValueError("Orphan partial matrix: do not silently overwrite")
        matrix = np.lib.format.open_memmap(partial, mode="w+", dtype=dtype, shape=(len(headlines), 1024))
    if not 0 <= completed <= len(headlines):
        raise ValueError("Invalid resume offset")
    started = time.perf_counter()
    try:
        for first in range(completed, len(headlines), batch_size):
            end = min(first + batch_size, len(headlines))
            values = np.asarray(encode(headlines.text.iloc[first:end].tolist()), dtype=np.float32)
            if values.shape != (end - first, 1024) or not np.isfinite(values).all() or (np.linalg.norm(values, axis=1) == 0).any():
                raise ValueError("Encoder must return nonzero finite [batch,1024] vectors")
            matrix[first:end] = values
            matrix.flush()
            atomic_json(progress_file, {"identity": identity, "completed_rows": end,
                                       "elapsed_seconds": elapsed + time.perf_counter() - started})
            if first == completed or end == len(headlines) or end // batch_size % 100 == 0:
                print(f"GTE {end}/{len(headlines)}", flush=True)
    finally:
        matrix.flush()
        matrix._mmap.close()
        del matrix
    # Index uses the exact original headline order, not lexicographic hid order.
    atomic_json(output / "hid_index.json", {h: i for i, h in enumerate(headlines.hid)})
    meta = {"identity": identity, "completed_rows": len(headlines),
            "elapsed_seconds": elapsed + time.perf_counter() - started, "status": "complete"}
    # Store completion metadata first; a crash before rename resumes from partial.
    atomic_json(meta_file, meta)
    os.replace(partial, final)
    validate_embeddings(output, headlines)
    progress_file.unlink(missing_ok=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["US", "CN"], required=True)
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--model", help="Local model directory or Hugging Face model ID")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--model-dtype", choices=["float16", "float32"], default="float32",
                        help="Inference weight dtype; cache dtype is controlled separately by --dtype")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--benchmark-count", type=int, default=1000)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_length <= 0 or args.benchmark_count <= 0:
        parser.error("batch/length/count must be positive")
    directory = args.artifact_root / args.market
    headlines = pd.read_parquet(directory / "headlines.parquet")
    validate_headlines(headlines)
    import torch
    from torch.nn import functional as F
    from transformers import AutoModel, AutoTokenizer
    model_id = args.model or ("thenlper/gte-large" if args.market == "US" else "thenlper/gte-large-zh")
    device = "cuda" if torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    if args.device != "auto":
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; install a compatible CUDA PyTorch wheel")
    if device == "cpu" and args.model_dtype == "float16":
        raise ValueError("Use float32 model inference on CPU")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=args.revision, local_files_only=args.local_files_only)
    model = AutoModel.from_pretrained(model_id, revision=args.revision, local_files_only=args.local_files_only,
                                      torch_dtype=getattr(torch, args.model_dtype), use_safetensors=True).to(device).eval()
    token_count = 0

    def encode(texts):
        nonlocal token_count
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt").to(device)
        token_count += int(inputs["attention_mask"].sum())
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            return F.normalize(pooled, p=2, dim=1).float().cpu().numpy()

    identity = {"model": model_id, "requested_revision": args.revision,
                "resolved_revision": getattr(model.config, "_commit_hash", None),
                "pooling": "attention-mask mean pooling then L2", "max_length": args.max_length,
                "torch_version": torch.__version__, "model_dtype": args.model_dtype}
    if args.benchmark_only:
        texts = headlines.text.iloc[:args.benchmark_count].tolist()
        encode(texts[:min(len(texts), args.batch_size)])
        token_count = 0
        started = time.perf_counter()
        for first in range(0, len(texts), args.batch_size):
            encode(texts[first:first + args.batch_size])
        seconds = time.perf_counter() - started
        report = {"benchmark_only": True, "rows": len(texts), "all_headlines": len(headlines),
                  "seconds": seconds, "tokens": token_count, "estimated_full_hours": seconds / len(texts) * len(headlines) / 3600,
                  "device": device, "identity": identity}
        destination = ROOT / "logs" / f"gte_benchmark_{args.market}.json"
        destination.parent.mkdir(exist_ok=True)
        atomic_json(destination, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(encode_all(headlines, directory / "emb", encode, identity, args.batch_size, args.dtype), indent=2))


if __name__ == "__main__":
    main()
