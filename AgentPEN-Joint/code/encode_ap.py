"""Encode each exact eligible title once, with the English GTE checkpoint used by CMIN-US."""

from pathlib import Path
import argparse, time, json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import BertTokenizerFast, BertModel
from pathlib import Path
import hashlib

HERE = Path(__file__).resolve().parent
AP = "AgentPEN-US"


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


from source_data.features import fingerprint

MODEL_SHA = "4b13b8593311201737b0acaa24f33c39e2d07953e5ba13fc6ff0c6242d13e1b5"


def main(directory, device):
    assert digest(directory / "model.safetensors") == MODEL_SHA
    torch.set_num_threads(3)
    h = pd.read_parquet(HERE / "cache" / f"{AP}_articles.parquet")
    assert list(h.index) == list(range(1, len(h) + 1))
    idx, texts = pd.factorize(h.text, sort=False)
    tok = BertTokenizerFast.from_pretrained(directory, local_files_only=True)
    net = (
        BertModel.from_pretrained(
            directory,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        )
        .eval()
        .to(device)
    )
    t0 = time.time()
    order = np.argsort([len(x) for x in texts], kind="stable")
    vec = np.zeros((len(texts), 1024), "float16")
    with torch.inference_mode():
        for i in range(0, len(order), 128):
            j = order[i : i + 128]
            x = tok(
                texts[j].tolist(),
                padding=True,
                max_length=512,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            hidden = net(**x).last_hidden_state
            m = x.attention_mask.unsqueeze(-1).to(hidden.dtype)
            emb = F.normalize((hidden * m).sum(1) / m.sum(1).clamp_min(1), dim=1)
            vec[j] = emb.float().cpu().numpy()
            assert np.isfinite(vec[j]).all()
            if i % 1280 == 0:
                print("encoded", i + len(j), len(texts), round(time.time() - t0, 2), flush=True)
    assert np.allclose(np.linalg.norm(vec.astype("f"), axis=1), 1, atol=0.003)
    table = np.zeros((len(h) + 1, 1024), "float16")
    table[1:] = vec[idx]
    np.save(HERE / "cache" / f"{AP}_gte.npy", table)
    info = dict(
        model="thenlper/gte-large",
        revision="4bef63f39fcc5e2d6b0aae83089f307af4970164",
        model_sha256=MODEL_SHA,
        device=device,
        torch=torch.__version__,
        texts=len(texts),
        headline_hid_text_sha256=fingerprint(h),
        n=len(h),
        seconds=time.time() - t0,
    )
    (HERE / "audit" / "encoding.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    main(a.model, a.device)
