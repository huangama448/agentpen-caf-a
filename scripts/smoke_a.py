"""Deterministic SYNTHETIC integration check; never a CMIN experiment result.

Generate tiny raw-format US/CN fixtures, construct parquet data, run one epoch
on CPU (and CUDA when requested), verify caches/predictions/attention are saved.
Everything goes to a marked smoke workspace, never formal artifacts/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml

from data.build_dataset import (HEADLINE_SCHEMA, build_samples, check_no_leak,
                                clean_headlines, load_prices, save_samples, write_json)
from eval.train_a import run


def fixtures(destination: Path):
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2020-12-10", "2021-06-15")
    for market, ticker in (("US", "TOY_US"), ("CN", "合成测试公司")):
        raw = destination / "raw" / f"CMIN-{market}"
        (raw / "price/raw").mkdir(parents=True, exist_ok=True)
        close = 100 * np.cumprod(1 + np.where(np.arange(len(dates)) % 2, .01, -.01))
        pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Close": close, "High": close * 1.02,
                      "Low": close * .98, "Adj Close": close}).to_csv(raw / f"price/raw/{ticker}.csv", index=False)
        if market == "US":
            (raw / "news/raw").mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "ticker": ticker,
                          "name": "Synthetic Company Inc.",
                          "title": [f"Synthetic company quarterly result event {i}" for i in range(len(dates))]}).to_csv(raw / f"news/raw/{ticker}.csv", sep="\t", index=False)
        else:
            news = raw / f"news/preprocessed/{ticker}"
            news.mkdir(parents=True, exist_ok=True)
            for index, date in enumerate(dates):
                (news / date.strftime("%Y-%m-%d")).write_text(json.dumps({"text": list(f"这是合成测试新闻编号{index}")}, ensure_ascii=False) + "\n", encoding="utf-8")
        headlines, headline_stats = clean_headlines(raw, market)
        prices, price_stats = load_prices(raw, market)
        out = destination / "artifacts" / market
        out.mkdir(parents=True, exist_ok=True)
        headlines.to_parquet(out / "headlines.parquet", index=False)
        prices.to_parquet(out / "prices.parquet", index=False)
        # Intentionally fake signals only in the clearly marked synthetic workspace.
        scores = pd.DataFrame({"hid": headlines.hid, "relevance": 8})
        p0 = pd.DataFrame({"hid": headlines.hid, "p0_up": 0.6, "p0_down": 0.2, "p0_unc": 0.2})
        temporary, audit, _ = build_samples(headlines, prices, market)
        save_samples(out, "samples_tmp.parquet", temporary, audit)
        rows, audit, sample_stats = build_samples(headlines, prices, market, "formal", scores)
        save_samples(out, "samples.parquet", rows, audit)
        cohort = pd.DataFrame(rows)
        for mode in ("B3", "B5"):
            selected, selected_audit, _ = build_samples(headlines, prices, market, mode, scores, p0, cohort)
            save_samples(out, f"samples_{mode.lower()}.parquet", selected, selected_audit)
        check_no_leak(cohort, headlines, audit)
        (out / "emb").mkdir(exist_ok=True)
        np.save(out / "emb/gte.npy", rng.normal(size=(len(headlines), 1024)).astype(np.float32))
        write_json(out / "emb/hid_index.json", {hid: i for i, hid in enumerate(headlines.hid)})
        write_json(out / "SYNTHETIC_ONLY.json", {"warning": "NOT CMIN; NOT real GTE/LLM values; no performance conclusions",
                                                "headline_stats": headline_stats, "price_stats": price_stats,
                                                "sample_stats": sample_stats})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "both"], default="both")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "results/SMOKE_A")
    args = parser.parse_args()
    fixtures(args.work_dir)
    config = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    config.update({"artifact_root": str((args.work_dir / "artifacts").resolve()),
                   "output_root": str((args.work_dir / "runs").resolve()),
                   "epochs": 1, "patience": 1, "batch_size": 16})
    devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    results = []
    for device in devices:
        if device == "cuda" and not torch.cuda.is_available():
            results.append({"device": device, "status": "skipped: CUDA not available"})
            continue
        for market in ("US", "CN"):
            for model in ("B0", "B1", "B2", "B3", "B5"):
                experiment = {**config, "device": device, "market": market, "model": model,
                              "sample_file": {"B3": "samples_b3.parquet", "B5": "samples_b5.parquet"}.get(model, "samples.parquet")}
                folder = run(experiment, validation_only=True, smoke=True)
                assert (folder / "val_predictions.csv").exists()
                assert not (folder / "test_predictions.csv").exists()
                results.append({"device": device, "market": market, "model": model,
                                "status": "passed", "folder": str(folder)})
    report = {"synthetic_only": True, "formal_cmin_experiments_completed": False,
              "warning": "One-epoch integration checks; do not cite as experiment accuracy",
              "runs": results}
    write_json(args.work_dir / "verification.json", report)
    print(json.dumps({"synthetic_only": True, "runs_passed": sum(r["status"] == "passed" for r in results),
                      "report": str(args.work_dir / "verification.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
