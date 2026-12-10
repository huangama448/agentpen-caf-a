"""B-17 大模型成本统计（10.6 节前四行 + 精度–成本总表的大模型列）。

汇总 logs/cost/main/*.json；用子集思考采样的实测速度外推"全部标题都思考"的成本，算按需思考的节省比例。
输出 results/llm_cost.csv、results/llm_cost.md

python eval/llm_cost.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import ROOT, results_dir  # noqa: E402

STEP_NAME = {"relevance": "相关性打分", "forward": "前向取隐藏状态", "sample_nothink": "子集采样（不思考）",
             "sample_think": "子集采样（思考）", "semantic_cluster": "语义聚类裁判", "think_budget": "按需思考",
             "memory_test": "记忆检验"}


def load(tag: str) -> pd.DataFrame:
    recs = [json.loads(p.read_text()) for p in sorted((ROOT / "logs" / "cost" / tag).glob("*.json"))]
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    df = load(a.tag)
    if df.empty:
        return print("没有成本记录")
    g = df.groupby(["market", "step"]).agg(n_items=("n_items", "sum"), n_calls=("n_calls", "sum"),
                                           in_tokens=("in_tokens", "sum"), out_tokens=("out_tokens", "sum"),
                                           seconds=("seconds", "sum"), peak_mem_gb=("peak_mem_gb", "max")).reset_index()
    g["hours"] = g.seconds / 3600
    g["步骤"] = g.step.map(STEP_NAME).fillna(g.step)
    g.to_csv(results_dir() / "llm_cost.csv", index=False)

    lines = ["# 大模型成本", "", "| 市场 | 步骤 | 条数 | 调用 | 输入 token | 生成 token | 耗时(h) | 显存峰值(GB) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in g.itertuples():
        lines.append(f"| {r.market} | {r.步骤} | {r.n_items} | {r.n_calls} | {r.in_tokens:,} | {r.out_tokens:,} | "
                     f"{r.hours:.2f} | {'' if pd.isna(r.peak_mem_gb) else f'{r.peak_mem_gb:.1f}'} |")

    lines += ["", "## 按需思考 vs 全部标题都思考（外推）", "",
              "| 市场 | 标题总数 | 实际思考条数 | 实际生成 token | 实际耗时(h) | 全部思考估算 token | 全部思考估算耗时(h) | 节省比例 |",
              "|---|---|---|---|---|---|---|---|"]
    for m in g.market.unique():
        tb = df[(df.market == m) & (df.step == "think_budget")]
        st = g[(g.market == m) & (g.step == "sample_think")]
        if tb.empty or st.empty:
            continue
        N = int(tb.n_headlines.max())
        per_tok = st.out_tokens.iloc[0] / max(st.n_calls.iloc[0], 1)        # 每次思考调用平均生成 token
        per_sec = st.seconds.iloc[0] / max(st.n_calls.iloc[0], 1)            # 每次思考调用平均耗时（批处理下）
        called = int(tb.n_items.sum())
        full_tok, full_h = N * per_tok, N * per_sec / 3600
        lines.append(f"| {m} | {N} | {called} | {int(tb.out_tokens.sum()):,} | {tb.seconds.sum()/3600:.2f} | "
                     f"{full_tok:,.0f} | {full_h:.1f} | {1 - called / N:.1%} |")
    lines += ["", "注：全部思考估算 = 标题总数 × 子集思考采样的单次平均生成 token / 耗时。"
              "\"假想：全部标题采样算语义熵\" 一行 = 标题总数 ×（10 次不思考 + 5 次思考）的单次成本，同法外推："]
    for m in g.market.unique():
        nt = g[(g.market == m) & (g.step == "sample_nothink")]
        st = g[(g.market == m) & (g.step == "sample_think")]
        tb = df[(df.market == m) & (df.step == "think_budget")]
        if nt.empty or st.empty or tb.empty:
            continue
        N = int(tb.n_headlines.max())
        h = N * (nt.seconds.iloc[0] / nt.n_items.iloc[0] + st.seconds.iloc[0] / st.n_items.iloc[0]) / 3600
        tok = N * (nt.out_tokens.iloc[0] / nt.n_items.iloc[0] + st.out_tokens.iloc[0] / st.n_items.iloc[0])
        lines.append(f"- {m}：约 {tok:,.0f} 生成 token，约 {h:.1f} GPU 小时")
    md = "\n".join(lines)
    (results_dir() / "llm_cost.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
