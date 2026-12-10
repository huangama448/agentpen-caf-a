"""7.4 节 步骤三（采样部分）：子集多次采样。

子集：训练期、相关分 ≥ 5 的标题按股票分层抽 2,000 条；验证期同样条件抽 300 条（种子 2026）。
每条：不思考采样 N=10，思考采样 N=5（只用 </think> 之后的答案）。
输出（artifacts/{M}/llm/{tag}/）：
  subset.parquet          hid, ticker, sub_split(train/val)
  sample_nothink.jsonl    {hid, mode, n_in, outs:[{text, n_tok, finish}]}
  sample_think.jsonl

python llm/sample_subset.py --market US --n 10 --n-think 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import (NOTHINK, SEED, THINK, CostLog, add_backend_args, append_jsonl, chunks,  # noqa: E402
                        done_keys, lang_of, llm_dir, load_headlines, make_backend, maybe_limit)
from llm.prompts import DIR_USER  # noqa: E402


def stratified(df: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """按 ticker 分层：名额按各股票条数比例分配（最大余数法），每只股票内随机抽。"""
    if len(df) <= k:
        return df
    cnt = df["ticker"].value_counts()
    raw = cnt / cnt.sum() * k
    q = np.floor(raw).astype(int)
    rem = k - q.sum()
    q[(raw - q).sort_values(ascending=False).index[:rem]] += 1
    parts = [g.sample(min(q[t], len(g)), random_state=seed) for t, g in df.groupby("ticker") if q[t] > 0]
    return pd.concat(parts)


def make_subset(market: str, tag: str, n_train: int, n_val: int, min_rel: float) -> pd.DataFrame:
    out = llm_dir(market, tag) / "subset.parquet"
    if out.exists():
        return pd.read_parquet(out)
    hl = load_headlines(market)
    rel = pd.read_parquet(llm_dir(market, "main") / "relevance.parquet")
    df = hl.merge(rel[["hid", "relevance"]], on="hid")
    df = df[df["relevance"] >= min_rel]
    tr = stratified(df[df["split"] == "train"], n_train, SEED).assign(sub_split="train")
    va = stratified(df[df["split"] == "val"], n_val, SEED).assign(sub_split="val")
    sub = pd.concat([tr, va])[["hid", "ticker", "sub_split"]].reset_index(drop=True)
    sub.to_parquet(out, index=False)
    print(f"子集：train {len(tr)}，val {len(va)}，股票数 {sub.ticker.nunique()}")
    return sub


def run_mode(be, a, lang, todo: pd.DataFrame, thinking: bool, n: int):
    mode = "think" if thinking else "nothink"
    raw = llm_dir(a.market, a.tag) / f"sample_{mode}.jsonl"
    done = done_keys(raw)
    todo = todo[~todo["hid"].isin(done)]
    print(f"[{mode}] 待跑 {len(todo)} 条 × N={n}")
    if not len(todo):
        return
    p = THINK if thinking else NOTHINK
    with CostLog(a.market, f"sample_{mode}", a.tag, model=a.model, n=n, **p) as cl:
        for part in chunks(todo.to_dict("records"), a.batch):
            prompts = [be.chat(DIR_USER[lang].format(company=r["company"], ticker=r["ticker"], title=r["text"]),
                               thinking=thinking) for r in part]
            res = be.generate(prompts, n=n, **p)
            recs = []
            for r, g in zip(part, res):
                recs.append(dict(hid=r["hid"], mode=mode, n_in=g["n_in"], outs=g["outs"]))
                cl.add(1, g["n_in"] * n, sum(o["n_tok"] for o in g["outs"]), n)
            append_jsonl(raw, recs)


def main():
    ap = add_backend_args(argparse.ArgumentParser())
    ap.add_argument("--n", type=int, default=10, help="不思考采样次数")
    ap.add_argument("--n-think", type=int, default=5, help="思考采样次数（检查点 2 不过可降到 3）")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--min-rel", type=float, default=5)
    ap.add_argument("--mode", default="both", choices=["both", "nothink", "think"])
    ap.add_argument("--max-tokens-think", type=int, default=THINK["max_tokens"], help="来不及时降到 512")
    a = ap.parse_args()
    THINK["max_tokens"] = a.max_tokens_think
    lang = lang_of(a.market)

    hl = load_headlines(a.market)
    if a.limit:  # 测速：随机取 limit 条，不建子集
        todo = maybe_limit(hl, a.limit).assign(sub_split="speed")
    else:
        sub = make_subset(a.market, a.tag, a.n_train, a.n_val, a.min_rel)
        todo = sub[["hid", "sub_split"]].merge(hl, on="hid", how="left")
    be = make_backend(a)
    if a.mode in ("both", "nothink"):
        run_mode(be, a, lang, todo, False, a.n)
    if a.mode in ("both", "think"):
        run_mode(be, a, lang, todo, True, a.n_think)


if __name__ == "__main__":
    main()
