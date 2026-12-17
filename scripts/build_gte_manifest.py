# Codex 辅助编写本模块，校验 GTE 身份、文件和独立回放。个人复核见 README_C。
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.contracts import require, validate_embeddings, validate_headlines
from scripts.encode_gte import headline_fingerprint
from scripts.atomic_io import atomic_json

MODELS = {
    "US": ("thenlper/gte-large", "4bef63f39fcc5e2d6b0aae83089f307af4970164"),
    "CN": ("thenlper/gte-large-zh", "64c364e579de308104a9b2c170ca009502f4f545"),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def replay(h, matrix, identity, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    name = identity["model"]
    revision = identity["resolved_revision"]
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = (
        AutoModel.from_pretrained(
            name, revision=revision, use_safetensors=True, torch_dtype=torch.float32
        )
        .eval()
        .to(device)
    )
    results = []
    with torch.inference_mode():
        for i in np.linspace(0, len(h) - 1, min(5, len(h)), dtype=int):
            inputs = tok(h.text.iloc[i], truncation=True, max_length=512, return_tensors="pt").to(device)
            hidden = model(**inputs).last_hidden_state[0]
            vector = hidden[inputs.attention_mask[0].bool()].mean(0).cpu().numpy()
            a = vector / np.linalg.norm(vector)
            b = matrix[i].astype(np.float32)
            cosine = float(a @ b / np.linalg.norm(b))
            require(cosine >= 0.999, f"GTE replay mismatch {i}")
            results.append(dict(hid=h.hid.iloc[i], cosine=cosine, max_abs=float(abs(a - b).max())))
    return results


def inspect_market(root, market, device=None):
    d = root / market
    require(not (d / "SYNTHETIC_ONLY.json").exists(), "synthetic input")
    h = pd.read_parquet(d / "headlines.parquet")
    validate_headlines(h)
    emb = d / "emb"
    meta = read(emb / "gte_meta.json")
    identity = meta["identity"]
    model, rev = MODELS[market]
    require(meta["status"] == "complete" and meta["completed_rows"] == len(h), "partial GTE")
    expected = dict(
        model=model,
        requested_revision=rev,
        resolved_revision=rev,
        pooling="attention-mask mean pooling then L2",
        max_length=512,
        headline_hid_text_sha256=headline_fingerprint(h),
        **validate_embeddings(emb, h),
    )
    for k, v in expected.items():
        require(identity[k] == v, f"{market} GTE {k} mismatch")
    require(identity["model_dtype"] in ("float16", "float32"), "model precision")
    require(read(emb / "hid_index.json") == dict(zip(h.hid, range(len(h)))), "hid order")
    matrix = np.load(emb / "gte.npy", mmap_mode="r")
    error = max(
        float(abs(np.linalg.norm(matrix[i : i + 4096].astype(np.float32), axis=1) - 1).max())
        for i in range(0, len(h), 4096)
    )
    require(error <= 0.002, "unit norm")
    files = [d / "headlines.parquet", emb / "gte.npy", emb / "hid_index.json", emb / "gte_meta.json"]
    result = dict(
        identity=identity,
        max_norm_error=error,
        tolerance=0.002,
        files={p.relative_to(root).as_posix(): sha(p) for p in files},
    )
    if device:
        result["replay"] = replay(h, matrix, identity, device)
    return result


def verify(root, market, manifest):
    current = inspect_market(root, market)
    recorded = manifest[market]
    for k in current:
        require(current[k] == recorded[k], f"{market} GTE manifest mismatch: {k}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--recheck", choices=["cpu", "cuda"])
    args = p.parse_args()
    require(not args.output.exists(), "use a new manifest path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, {m: inspect_market(args.artifact_root, m, args.recheck) for m in MODELS})


if __name__ == "__main__":
    main()
