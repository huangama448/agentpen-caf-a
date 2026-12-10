"""10.7 节 记忆检验：只给"股票 + 日期"、不给新闻，问次日涨跌。

测试期随机 500 个样本（种子 2026），不思考、贪心。
  - 对 50% 做单侧二项检验（方案规定）；
  - 另对"总猜多数类"的准确率做二项检验（测试期涨跌不平衡时，只比 50% 会高估记忆）。
输出 results/memory_test_{M}.json、artifacts/{M}/llm/main/memory_raw.jsonl

python eval/memory_test.py --market US
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import (SEED, CostLog, add_backend_args, append_jsonl, art_dir, lang_of, llm_dir,  # noqa: E402
                        make_backend, results_dir)
from llm.prompts import MEM_USER, parse_updown  # noqa: E402


def main():
    ap = add_backend_args(argparse.ArgumentParser())
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    lang = lang_of(a.market)
    s = pd.read_parquet(art_dir(a.market) / "samples.parquet")
    s = s[s.split == "test"].sample(min(a.n, (s.split == "test").sum()), random_state=SEED).reset_index(drop=True)
    s["T"] = pd.to_datetime(s["T"]).dt.strftime("%Y-%m-%d")

    be = make_backend(a)
    prompts = [be.chat(MEM_USER[lang].format(ticker=r.ticker, date=r.T)) for r in s.itertuples()]
    with CostLog(a.market, "memory_test", a.tag, model=a.model) as cl:
        res = be.generate(prompts, n=1, temperature=0.0, max_tokens=64)
        cl.add(len(res), sum(g["n_in"] for g in res), sum(g["outs"][0]["n_tok"] for g in res), len(res))
    raw = llm_dir(a.market, a.tag) / "memory_raw.jsonl"
    raw.unlink(missing_ok=True)
    append_jsonl(raw, [dict(sid=r.sid, ticker=r.ticker, T=r.T, y=int(r.y), text=g["outs"][0]["text"])
                       for r, g in zip(s.itertuples(), res)])

    s["ans"] = [parse_updown(g["outs"][0]["text"], lang) for g in res]
    ok = s[s.ans.notna()]
    correct = int(((ok.ans == "up").astype(int) == ok.y).sum())
    n = len(ok)
    base = max(s.y.mean(), 1 - s.y.mean())
    out = dict(n_sampled=len(s), n_parsed=n, acc_parsed=correct / max(n, 1), acc_all_unparsed_wrong=correct / len(s),
               answer_up_ratio=float((ok.ans == "up").mean()) if n else None,
               p_vs_50=binomtest(correct, n, 0.5, alternative="greater").pvalue if n else None,
               majority_acc=float(base),
               p_vs_majority=binomtest(correct, n, base, alternative="greater").pvalue if n else None)
    out["结论"] = ("存在记忆迹象（p<0.05），报告中讨论" if out["p_vs_majority"] is not None and out["p_vs_majority"] < 0.05
                 else "未发现明显记忆")
    (results_dir() / f"memory_test_{a.market}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
