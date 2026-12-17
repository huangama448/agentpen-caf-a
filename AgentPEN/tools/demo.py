"""Offline software check. Simulated prices, annotations and unit vectors only."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


def fixture(root):
    rng = np.random.default_rng(79)
    dates = pd.bdate_range("2020-11-01", "2021-06-30").strftime("%Y-%m-%d")
    ps, hs, rels, vecs = [], [], [], []
    for ticker in ("SIM1", "SIM2"):
        price = 100.0
        for day in dates:
            price *= np.exp(rng.normal(0, 0.015))
            ps.append((ticker, day, price, price * 1.02, price * 0.98))
            if rng.random() < 0.4:
                continue
            key = f"sim_{len(hs)}"
            hs.append((key, ticker, day, f"Simulated event {key}", ticker))
            rels.append(
                (
                    key,
                    rng.integers(2, 11),
                    rng.integers(0, 5),
                    "SIM1,SIM2" if rng.random() < 0.25 else ticker,
                )
            )
            v = rng.standard_normal(1024)
            vecs.append(v / np.linalg.norm(v))
    emb = root / "emb"
    emb.mkdir(parents=True, exist_ok=False)
    for filename, rows, cols in [
        ("prices", ps, "ticker date adjclose high low"),
        ("headlines", hs, "hid ticker date text company"),
        ("relevance", rels, "hid relevance duration affected"),
    ]:
        pd.DataFrame(rows, columns=cols.split()).to_parquet(
            root / (filename + ".parquet"), index=False
        )
    np.save(emb / "gte.npy", np.array(vecs, dtype="float16"))
    (emb / "hid_index.json").write_text(json.dumps({row[0]: i for i, row in enumerate(hs)}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    dst = ap.parse_args().output.resolve()
    dst.mkdir(parents=True, exist_ok=False)
    root = dst / "synthetic"
    fixture(root)
    train = dst / "train"
    replay = dst / "replay"

    def run(folder, *opts):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "agentpen",
                str(root),
                str(folder),
                "--device",
                "cpu",
                "--threads",
                "2",
                "--batch-size",
                "32",
                *opts,
            ],
            check=True,
            cwd=Path(__file__).resolve().parents[1],
        )

    run(train, "--epochs", "2")
    seed = train / "seed_0"
    run(replay, "--checkpoint", str(seed / "best.pt"))
    for name in ("predictions.csv", "metrics.json", "evidence.jsonl"):
        if (seed / name).read_bytes() != (replay / name).read_bytes():
            raise RuntimeError(f"Replay mismatch: {name}")
    print("Synthetic training and test-set replay match. No financial data or LLM calls.")


if __name__ == "__main__":
    main()
