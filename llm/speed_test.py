"""B-4 测速 + B-5 检查点 1 规模建议。

先用 scripts/speed_test.sh 对 100 条标题跑一遍各步骤（输出到 tag=speed），再运行本脚本：
读 logs/cost/speed/*.json，按单条耗时外推全量时长，对照第 14 节阈值和 13.0 节降级规则给出建议。
注意：100 条时 vLLM 批处理没吃满，外推值偏保守（实际通常更快）。

python llm/speed_test.py --markets US CN --days 6 --hours-per-day 20
→ logs/speed_test.json、docs/checkpoint1.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import ROOT, load_headlines, logs_dir  # noqa: E402

LIMITS = {"relevance": 10, "forward": 5, "sample": 8}  # 第 14 节阈值（小时，单个市场）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", nargs="+", default=["US", "CN"])
    ap.add_argument("--subset", type=int, default=2300)
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--n-think", type=int, default=5)
    ap.add_argument("--days", type=float, default=6, help="B 的大模型计算可用天数（第 3–9 天）")
    ap.add_argument("--hours-per-day", type=float, default=20)
    a = ap.parse_args()
    recs = [json.loads(p.read_text()) for p in (ROOT / "logs" / "cost" / "speed").glob("*.json")]
    df = pd.DataFrame(recs)
    est, notes = {}, []
    for m in a.markets:
        d = df[df.market == m].groupby("step").agg(n=("n_items", "sum"), sec=("seconds", "sum"),
                                                   out=("out_tokens", "sum"), calls=("n_calls", "sum"))
        if d.empty:
            notes.append(f"{m}：没有测速记录")
            continue
        N = len(load_headlines(m))
        per = lambda s: d.loc[s, "sec"] / max(d.loc[s, "n"], 1) if s in d.index else float("nan")  # noqa: E731
        e = {"N_headlines": N,
             "relevance_h": N * per("relevance") / 3600,
             "forward_h": N * per("forward") / 3600,
             "sample_nothink_h": a.subset * per("sample_nothink") / 3600,
             "sample_think_h": a.subset * per("sample_think") / 3600 * a.n_think / 5,
             "think_budget_h": math.ceil(a.rho * N) * per("sample_think") / 5 / 3600,
             "judge_cluster_h": 1.0,  # 聚类裁判未测速，按 1 小时预留
             "memory_h": 0.1}
        if "sample_think" in d.index:
            e["think_tokens_mean"] = d.loc["sample_think", "out"] / max(d.loc["sample_think", "calls"], 1)
        e["total_h"] = sum(v for k, v in e.items() if k.endswith("_h") and not math.isnan(v))
        est[m] = e
        for key, lim in [("relevance_h", 10), ("forward_h", 5)]:
            if e[key] > lim:
                notes.append(f"{m} {key} 预计 {e[key]:.1f} h > {lim} h：见第 14 节备选")
        if e["sample_nothink_h"] + e["sample_think_h"] > 8:
            notes.append(f"{m} 子集采样预计 {e['sample_nothink_h'] + e['sample_think_h']:.1f} h > 8 h："
                         "思考 N 降到 3 → 子集 1,500 → max_tokens 512")

    budget = a.days * a.hours_per_day
    total = sum(e["total_h"] for e in est.values())
    no_think = total - sum(e["think_budget_h"] for e in est.values())
    us_only = est.get("US", {}).get("total_h", float("nan")) - est.get("US", {}).get("think_budget_h", 0) + \
        sum(e["relevance_h"] + e["forward_h"] for k, e in est.items() if k != "US")
    if total <= budget:
        level = 0
    elif no_think <= budget:
        level = 1
    elif us_only <= budget:
        level = 2
    else:
        level = 3
    out = dict(estimates=est, budget_h=budget, total_h=total, total_without_think_budget_h=no_think,
               level=level, notes=notes)
    (logs_dir() / "speed_test.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    L = ["# 检查点 1：测速与规模建议（成员 B）", "", f"可用 GPU 时间：{a.days} 天 × {a.hours_per_day} h = {budget:.0f} h", "",
         "| 市场 | 标题数 | 打分 | 前向 | 不思考采样 | 思考采样 | 按需思考 | 合计(h) |", "|---|---|---|---|---|---|---|---|"]
    for m, e in est.items():
        L.append(f"| {m} | {e['N_headlines']} | {e['relevance_h']:.1f} | {e['forward_h']:.1f} | {e['sample_nothink_h']:.1f} | "
                 f"{e['sample_think_h']:.1f} | {e['think_budget_h']:.1f} | {e['total_h']:.1f} |")
    L += ["", f"**合计 {total:.1f} h；去掉按需思考 {no_think:.1f} h → 建议降级级别：{level} 级**", ""]
    L += [f"- {n}" for n in notes] or ["- 各步骤均未超过第 14 节阈值"]
    L += ["", "（100 条测速时批处理未吃满，外推偏保守。）", "", "三人确认后写进 docs/decisions.md。"]
    p = ROOT / "docs" / "checkpoint1.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
