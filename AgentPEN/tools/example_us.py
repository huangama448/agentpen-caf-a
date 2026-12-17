"""Reconstruct a small real CMIN-US example from public release assets.

The ranges and checksums describe these exact snapshots, not arbitrary ZIPs.
We read a prefix of a DEFLATE stream for GTE to avoid fetching 1.26 GB.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile
import zlib

import numpy as np
import pandas as pd

URL = "https://github.com/huangama448/agentpen-caf-a/releases/download/"
A = "a-data-company-v2/A_prepare_US_company_v2.zip"
B = "b-complexity-v2/B_handoff_US.zip.part01"
C = "c-stage1-gte-v1/C_US_embeddings.zip"
TICKERS = ["AAPL", "ABBV", "ABT", "ACN"]


def check(data, sha):
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Release fingerprint differs, do not combine cache versions")
    return data


def read(asset, start, size, cache):
    key = cache / f"{asset.split('/')[-1]}.{start}.{size}"
    if not key.exists():
        req = urllib.request.Request(
            URL + asset,
            headers={"Range": f"bytes={start}-{start+size-1}", "User-Agent": "agentpen-research/1"},
        )
        with urllib.request.urlopen(req, timeout=180) as f:
            if start and f.status != 206:
                raise ValueError("Server lacks byte range support")
            data = f.read(size)
        if len(data) != size:
            raise IOError(f"Incomplete download {asset}")
        key.write_bytes(data)
    return key.read_bytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("--cache", default=Path(".download"), type=Path)
    args = ap.parse_args()
    dst, cache = args.output, args.cache
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError("Choose a new directory to keep existing data intact")
    cache.mkdir(exist_ok=True, parents=True)
    a = check(
        read(A, 0, 36465477, cache),
        "8c39db517eb61765e7dac97f41f6a5f7775094a4afe434083256ed4870bc6916",
    )
    z = zipfile.ZipFile(io.BytesIO(a))
    prices, heads = [
        pd.read_parquet(io.BytesIO(z.read(f"artifacts/US/{key}.parquet")))
        for key in ("prices", "headlines")
    ]
    b = check(
        read(B, 0, 9000000, cache),
        "76df2fe0fac7f820d35f269ce516d2079a764197b0ae6068a54a4b31a524d3ca",
    )
    scores = check(
        zlib.decompressobj(-15).decompress(b[61:]),
        "681349e0313c11b4e7acda2ace5409baf44a8985d886f1df73bc301ce786fbfa",
    )
    scores = pd.read_parquet(io.BytesIO(scores))
    tail = check(
        read(C, 1253138396, 3337470, cache),
        "ccfeaa01d2c19852435f1636dd2f960b601b85f56567478f587979c39bb3201a",
    )
    zc = zipfile.ZipFile(io.BytesIO(tail))
    idx = json.loads(zc.read("artifacts/US/emb/hid_index.json"))
    meta = json.loads(zc.read("artifacts/US/emb/gte_meta.json"))["identity"]
    digest = hashlib.sha256()
    for hid, text in zip(heads.hid, heads.text):
        digest.update(
            (json.dumps([hid, text], ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        )
    if digest.hexdigest() != meta["headline_hid_text_sha256"]:
        raise ValueError("GTE input/order mismatch")
    heads = heads[heads.ticker.isin(TICKERS)]
    prices = prices[prices.ticker.isin(TICKERS)][
        ["ticker", "date", "adjclose", "high", "low", "close"]
    ]
    scores = scores.set_index("hid").loc[heads.hid].reset_index()
    stream, digest, raw = zlib.decompressobj(-15), hashlib.sha256(), io.BytesIO()
    for i in range(5):
        data = read(C, i * 24000000, 24000000, cache)
        digest.update(data)
        raw.write(stream.decompress(data if i else data[54:]))
    if digest.hexdigest() != "65d98a716231aac5b1f667b8fa1b1a6a1b4652691f72fcbc688316cba32558c4":
        raise ValueError("GTE prefix fingerprint differs")
    raw.seek(0)
    if np.lib.format.read_magic(raw) != (1, 0):
        raise ValueError("Unexpected NPY header")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(raw)
    if shape != (670123, 1024) or fortran or dtype != np.float16:
        raise ValueError("Unexpected NPY layout")
    rows = np.asarray([idx[h] for h in heads.hid])
    matrix = np.frombuffer(
        raw.getbuffer(), dtype=dtype, offset=raw.tell(), count=(max(rows) + 1) * 1024
    ).reshape(-1, 1024)[rows]
    if not np.isfinite(matrix).all() or not np.allclose(
        np.linalg.norm(matrix.astype("f"), axis=1), 1, atol=0.003
    ):
        raise ValueError("Invalid embeddings")
    emb = dst / "emb"
    emb.mkdir(parents=True)
    for key, frame in [("prices", prices), ("headlines", heads), ("relevance", scores)]:
        frame.to_parquet(dst / (key + ".parquet"), index=False)
    np.save(emb / "gte.npy", matrix)
    (emb / "hid_index.json").write_text(json.dumps({h: i for i, h in enumerate(heads.hid)}))
    subset = hashlib.sha256()
    for hid, text in zip(heads.hid, heads.text):
        row = json.dumps([hid, text], ensure_ascii=False, separators=(",", ":")) + "\n"
        subset.update(row.encode())
    subset_meta = dict(
        model=meta["model"],
        revision=meta["resolved_revision"],
        headline_hid_text_sha256=subset.hexdigest(),
    )
    (emb / "gte_meta.json").write_text(json.dumps(subset_meta, indent=2) + "\n")
    (dst / "provenance.json").write_text(
        json.dumps(
            dict(
                source=URL,
                assets=[A, B, C],
                tickers=TICKERS,
                annotations="Qwen3-4B / B v2",
                embedding=meta["model"],
                revision=meta["resolved_revision"],
            ),
            indent=2,
        )
    )
    print("tickers", TICKERS, "price rows", len(prices), "headlines", len(heads))


if __name__ == "__main__":
    main()
