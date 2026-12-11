"""C-7 synthetic integration check. Never creates a real result or real GTE."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scripts.make_random_complexity import random_complexity


def fixture_frames(market="US", count=12):
    headlines, samples = [], []
    rng = np.random.default_rng(2026)
    ticker = "TOY" if market == "US" else "合成公司"
    for split, start in (("train", "2020-12-01"), ("val", "2021-02-01"), ("test", "2021-07-01")):
        for i, date in enumerate(pd.bdate_range(start, periods=count).strftime("%Y-%m-%d")):
            hid = f"{market}_{len(headlines):06d}"
            headlines.append(dict(hid=hid, ticker=ticker, date=date, split=split,
                                  text=f"Synthetic integration-only company earnings headline {i}", company="Synthetic Company"))
            samples.append(dict(sid=f"{market}_{ticker}_{date}", ticker=ticker, T=date, split=split, y=np.int8(i % 2),
                                price_feat=rng.normal(0, .01, 15).astype(np.float32).tolist(),
                                hids=[hid] + [""] * 9, day_idx=[4] + [0] * 9, mask=[1] + [0] * 9))
    return pd.DataFrame(headlines), pd.DataFrame(samples)


def write_fixture(directory, market="US", parquet=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SYNTHETIC_ONLY.json").write_text(json.dumps({"reason": "C integration test, not real GTE/LLM/CMIN"}), encoding="utf-8")
    headlines, samples = fixture_frames(market)
    complexity = random_complexity(headlines)
    rho0 = complexity.copy()
    rho0["called"] = np.int8(0)
    rho0[["q1_up", "q1_down", "q1_unc"]] = rho0[["p0_up", "p0_down", "p0_unc"]].to_numpy()
    frames = {"headlines.parquet": headlines, "samples.parquet": samples,
              "samples_b3.parquet": samples.copy(), "samples_b5.parquet": samples.copy(),
              "samples_tmp.parquet": samples.copy(), "complexity.parquet": complexity, "complexity_rho0.parquet": rho0}
    for name, frame in frames.items():
        if parquet:
            frame.to_parquet(directory / name, index=False)
        else:
            (directory / name).write_text("MOCKED IO ONLY; NOT A PARQUET FILE", encoding="utf-8")
    emb = directory / "emb"
    emb.mkdir(exist_ok=True)
    matrix = np.random.default_rng(2026).normal(size=(len(headlines), 1024)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    np.save(emb / "gte.npy", matrix)
    (emb / "hid_index.json").write_text(json.dumps({h: i for i, h in enumerate(headlines.hid)}), encoding="utf-8")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "results/SMOKE_C")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--models", nargs="+", choices=["b2", "b6", "b7", "caf", "caf_b3", "a6", "a7_rho0"],
                        default=["b2", "b6", "b7", "caf", "caf_b3", "a6", "a7_rho0"])
    args = parser.parse_args()
    import torch
    from eval.train import load_config, run, write_json
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    runs = []
    for market in ("US", "CN"):
        directory = args.work_dir / "artifacts" / market
        write_fixture(directory, market)
        for name in args.models:
            config = load_config(ROOT / f"configs/exp/{name}.yaml")
            config.update(market=market, artifact_root=str((args.work_dir / "artifacts").resolve()),
                          output_root=str((args.work_dir / "runs").resolve()), epochs=1, patience=1,
                          batch_size=8, device=args.device)
            folder = run(config, validation_only=True, smoke=True)
            runs.append({"market": market, "model": name, "folder": str(folder)})
    write_json(args.work_dir / "verification.json", {"synthetic_only": True, "formal_results": False,
                                                      "device": args.device, "runs": runs})


if __name__ == "__main__":
    main()
