"""基线 B4：大模型零样本（10.1 节）。合入团队仓库时可并到 models/baselines.py。

每个样本取窗口内标题（mask=1）的 P0 平均，p涨 > p跌 判涨。
思考版：只在"窗口内至少一条标题有思考结果"的样本上评估，被思考的标题用 Q1 代替 P0。
输出 results/B4_{M}.json、results/B4_{M}_pred.csv

python models/baseline_b4.py --market US
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import art_dir, results_dir  # noqa: E402


def metrics(y, p) -> dict:
    y, p = np.asarray(y, int), np.asarray(p, int)
    return dict(n=int(len(y)), acc=float(accuracy_score(y, p)), mcc=float(matthews_corrcoef(y, p)),
                f1=float(f1_score(y, p, zero_division=0)), up_ratio=float(p.mean()))


def predict(samples: pd.DataFrame, cpx: pd.DataFrame, use_think: bool) -> pd.DataFrame:
    c = cpx.set_index("hid")
    up = c.q1_up if use_think else c.p0_up
    down = c.q1_down if use_think else c.p0_down
    up, down, called = up.to_dict(), down.to_dict(), c.called.to_dict()
    rows = []
    for r in samples.itertuples():
        hids = [h for h, m in zip(r.hids, r.mask) if m and h]
        if not hids:
            continue
        pu, pd_ = np.mean([up[h] for h in hids]), np.mean([down[h] for h in hids])
        rows.append(dict(sid=r.sid, split=r.split, y=int(r.y), pred=int(pu > pd_), p_up=pu, p_down=pd_,
                         any_called=int(any(called[h] for h in hids))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", required=True)
    a = ap.parse_args()
    s = pd.read_parquet(art_dir(a.market) / "samples.parquet")
    cpx = pd.read_parquet(art_dir(a.market) / "complexity.parquet")
    out = {}
    base = predict(s, cpx, use_think=False)
    think = predict(s, cpx, use_think=True)
    for sp in ["val", "test"]:
        b = base[base.split == sp]
        out[f"B4_{sp}"] = metrics(b.y, b.pred)
        t = think[(think.split == sp) & (think.any_called == 1)]
        bt = base[(base.split == sp) & base.sid.isin(t.sid)]
        out[f"B4_think_{sp}"] = metrics(t.y, t.pred) if len(t) else None
        out[f"B4_same_subset_{sp}"] = metrics(bt.y, bt.pred) if len(bt) else None  # 同一子集上不思考版作对照
    (results_dir() / f"B4_{a.market}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    base.merge(think[["sid", "pred"]].rename(columns={"pred": "pred_think"}), on="sid") \
        .to_csv(results_dir() / f"B4_{a.market}_pred.csv", index=False)
    for k, v in out.items():
        if v:
            print(f"{k:22s} n={v['n']:<6d} ACC={v['acc']:.4f} MCC={v['mcc']:.4f} F1={v['f1']:.4f} 涨比例={v['up_ratio']:.2f}")


if __name__ == "__main__":
    main()
