"""7.6 节 步骤五：按需思考。

在每个划分（train/val/test）内把标题按 d̂ 从高到低排序，取前 ρ（默认 5%），思考模式采样 1 次 → Q1（独热）。
ρ = 0 时只写一个空结果（对应 1 级降级 / 消融 A7 的 ρ=0）。
输出：artifacts/{M}/llm/{tag}/think_budget_raw.jsonl、think_budget.parquet（hid, called, q1_up, q1_down, q1_unc, n_tok, truncated）

python llm/think_budget.py --market US --rho 0.05
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import (THINK, CostLog, add_backend_args, append_jsonl, chunks, done_keys, lang_of,  # noqa: E402
                        llm_dir, load_headlines, make_backend, read_jsonl)
from llm.prompts import DIR_USER, DIRS, parse_direction, split_think  # noqa: E402


def select(hl: pd.DataFrame, probe: pd.DataFrame, rel: pd.DataFrame, rho: float, min_rel: float) -> pd.DataFrame:
    df = hl.merge(probe[["hid", "d_hat"]], on="hid").merge(rel[["hid", "relevance"]], on="hid")
    df = df[df.relevance >= min_rel]
    parts = []
    for _, g in df.groupby("split"):
        k = math.ceil(rho * len(g)) if rho > 0 else 0
        parts.append(g.sort_values("d_hat", ascending=False, kind="mergesort").head(k))
    return pd.concat(parts) if parts else df.head(0)


def main():
    ap = add_backend_args(argparse.ArgumentParser())
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--min-rel", type=float, default=0,
                    help="只在相关分 ≥ 此值的标题里选（方案默认 0 = 全部标题；省时间可设 5，须写进 decisions.md）")
    a = ap.parse_args()
    lang = lang_of(a.market)
    d = llm_dir(a.market, a.tag)
    raw = d / "think_budget_raw.jsonl"
    hl = load_headlines(a.market)
    sel = select(hl, pd.read_parquet(d / "probe.parquet"), pd.read_parquet(d / "relevance.parquet"), a.rho, a.min_rel)
    if a.limit:
        sel = sel.head(a.limit)
    print(f"[{a.market}] ρ={a.rho}：选中 {len(sel)} 条（各划分：{sel.split.value_counts().to_dict()}）")

    done = done_keys(raw)
    todo = sel[~sel.hid.isin(done)]
    if len(todo):
        be = make_backend(a)
        with CostLog(a.market, "think_budget", a.tag, model=a.model, rho=a.rho, n_selected=len(sel),
                     n_headlines=len(hl), **THINK) as cl:
            for part in chunks(todo.to_dict("records"), a.batch):
                prompts = [be.chat(DIR_USER[lang].format(company=r["company"], ticker=r["ticker"], title=r["text"]),
                                   thinking=True) for r in part]
                res = be.generate(prompts, n=1, **THINK)
                append_jsonl(raw, [dict(hid=r["hid"], n_in=g["n_in"], out=g["outs"][0]) for r, g in zip(part, res)])
                cl.add(len(part), sum(g["n_in"] for g in res), sum(g["outs"][0]["n_tok"] for g in res), len(part))

    keep = set(sel.hid)
    rows = []
    for r in read_jsonl(raw):
        if r["hid"] not in keep:
            continue
        text, closed = split_think(r["out"]["text"])
        dr, _ = parse_direction(text, lang) if text else (None, "")
        oh = [float(dr == k) for k in DIRS] if dr else [np.nan] * 3
        rows.append(dict(hid=r["hid"], called=int(dr is not None), q1_up=oh[0], q1_down=oh[1], q1_unc=oh[2],
                         n_tok=r["out"]["n_tok"], truncated=int(not closed)))
    out = pd.DataFrame(rows, columns=["hid", "called", "q1_up", "q1_down", "q1_unc", "n_tok", "truncated"])
    out = out.drop_duplicates("hid", keep="last")
    out.to_parquet(d / "think_budget.parquet", index=False)
    if len(out):
        print(f"成功解析 {out.called.sum()}/{len(out)}；截断 {out.truncated.mean():.1%}；平均生成 {out.n_tok.mean():.0f} token")


if __name__ == "__main__":
    main()
