"""7.2 节 步骤一：全部标题的相关性打分（复现 AgentPEN 原文表 8）。

不思考模式、贪心解码；解析失败用采样重试 1 次，仍失败记相关分 = 0、parse_ok = 0。
原始输出 → artifacts/{M}/llm/{tag}/relevance_raw.jsonl（断点续跑）
结果     → artifacts/{M}/llm/{tag}/relevance.parquet：hid, relevance, duration, affected, parse_ok
交给 A   → complexity/{M}_relevance.parquet（同内容，只在 tag=main 全量时写）

python llm/score_relevance.py --market US
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import (NOTHINK, CostLog, add_backend_args, append_jsonl, chunks, done_keys, handoff, lang_of,  # noqa: E402
                        llm_dir, load_headlines, make_backend, maybe_limit, read_jsonl)
from llm.prompts import REL_SYS, REL_USER, parse_relevance  # noqa: E402

MAX_TOKENS = 128  # 7.1 节不思考上限 64；"受影响股票"列表常超过 64，放宽到 128（README 已注明）


def build(df: pd.DataFrame, raw: Path) -> pd.DataFrame:
    recs = read_jsonl(raw)
    rows = {}
    for r in recs:
        rows[r["hid"]] = r  # 同一 hid 多次出现时取最后一次
    out = []
    for hid in df["hid"]:
        r = rows.get(hid)
        p = r.get("parsed") if r else None
        out.append(dict(hid=hid, relevance=int(round(p["relevance"])) if p else 0,  # 接口要求 0–10 整数
                        duration=p["duration"] if p else float("nan"),
                        affected=p["affected"] if p else "", parse_ok=int(p is not None)))
    return pd.DataFrame(out)


def main():
    ap = add_backend_args(argparse.ArgumentParser())
    a = ap.parse_args()
    lang = lang_of(a.market)
    out_dir = llm_dir(a.market, a.tag)
    raw = out_dir / "relevance_raw.jsonl"

    df = maybe_limit(load_headlines(a.market), a.limit)
    done = done_keys(raw)
    todo = df[~df["hid"].isin(done)].reset_index(drop=True)
    print(f"[{a.market}] 标题 {len(df)} 条，已完成 {len(done)}，待跑 {len(todo)}")

    if len(todo):
        be = make_backend(a)
        with CostLog(a.market, "relevance", a.tag, model=a.model, backend=a.backend) as cl:
            for part in chunks(todo.to_dict("records"), a.batch):
                prompts = [be.chat(REL_USER[lang].format(ticker=r["ticker"], company=r["company"], title=r["text"],
                                                         date=r["date"]), system=REL_SYS[lang]) for r in part]
                res = be.generate(prompts, n=1, temperature=0.0, max_tokens=MAX_TOKENS)
                recs = []
                for r, g in zip(part, res):
                    o = g["outs"][0]
                    recs.append(dict(hid=r["hid"], text=o["text"], n_in=g["n_in"], n_out=o["n_tok"],
                                     finish=o["finish"], parsed=parse_relevance(o["text"]), retry=0))
                    cl.add(1, g["n_in"], o["n_tok"], 1)
                bad = [i for i, rec in enumerate(recs) if rec["parsed"] is None]
                if bad:  # 重试 1 次：贪心重跑会得到同样结果，所以用不思考采样参数
                    res2 = be.generate([prompts[i] for i in bad], n=1, temperature=NOTHINK["temperature"],
                                       top_p=NOTHINK["top_p"], max_tokens=MAX_TOKENS)
                    for i, g in zip(bad, res2):
                        o = g["outs"][0]
                        recs[i].update(text2=o["text"], parsed=parse_relevance(o["text"]), retry=1)
                        cl.add(0, g["n_in"], o["n_tok"], 1)
                append_jsonl(raw, recs)

    out = build(df, raw)
    out.to_parquet(out_dir / "relevance.parquet", index=False)
    handoff(out, a.market, "relevance", a.tag, a.limit)
    ok = out["parse_ok"].mean()
    print(f"解析成功率 {ok:.2%}（验收 > 98%）；相关分 ≥ 5 的比例 {(out['relevance'] >= 5).mean():.2%}")
    print(out["relevance"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
