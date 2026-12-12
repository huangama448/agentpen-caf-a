"""Export real B2 error candidates for A-15, without inventing causal explanations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from data.build_dataset import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--market", choices=["US", "CN"], required=True)
    parser.add_argument("--artifact-root", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    meta = json.loads((args.run / "meta.json").read_text(encoding="utf-8"))
    if meta.get("smoke_only") or meta.get("synthetic_only") or meta.get("validation_only"):
        raise SystemExit("A-15 requires formal test predictions, not smoke or tuning outputs")
    if meta["config"]["model"] != "B2" or meta["config"]["market"] != args.market:
        raise SystemExit("Use a formal B2 run for the requested market")
    market_dir = args.artifact_root / args.market
    predictions = pd.read_csv(args.run / "test_predictions.csv", dtype={"sid": str, "ticker": str, "T": str})
    errors = predictions.loc[predictions.y != predictions.prediction].copy()
    errors["confidence"] = errors[["p_up", "p_down"]].max(axis=1)
    errors = errors.sort_values(["confidence", "sid"], ascending=[False, True]).head(args.limit)
    samples = pd.read_parquet(market_dir / "samples.parquet").set_index("sid")
    headlines = pd.read_parquet(market_dir / "headlines.parquet").set_index("hid")
    complexity_path = market_dir / "complexity.parquet"
    complexity = pd.read_parquet(complexity_path).set_index("hid") if complexity_path.exists() else None
    attention = {}
    for line in (args.run / "test_attention.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        attention[item["sid"]] = item["attention"]
    candidates = []
    for prediction in errors.to_dict("records"):
        sid = prediction["sid"]
        sample = samples.loc[sid]
        texts = []
        for slot, (hid, mask) in enumerate(zip(sample["hids"], sample["mask"])):
            if not mask:
                continue
            row = headlines.loc[hid]
            item = {"hid": hid, "date": row["date"], "title": row["text"],
                    "attention": float(attention[sid][slot]) if sid in attention else None}
            if complexity is not None and hid in complexity.index:
                values = complexity.loc[hid]
                item.update({k: float(values[k]) for k in ("relevance", "s_hat_P", "s_hat_Q", "d_hat")})
            texts.append(item)
        candidates.append({**prediction, "news": texts,
                           "human_analysis": "待人工核对错误来源与适用边界；不能仅凭模型预测错误断言原因"})
    output = args.run / "a_failure_candidates.json"
    write_json(output, {"formal_errors_total": int((predictions.y != predictions.prediction).sum()),
                        "candidates": candidates, "status": "candidates_not_completed_case_analysis"})
    print(output)


if __name__ == "__main__":
    main()
