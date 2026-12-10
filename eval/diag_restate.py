"""10.4 节 诊断 5："复述股价"类标题（B-16）。

步骤：
  1) 正则找出只报道当日价格变动的标题 → artifacts/{M}/restate_hits.parquet
  2) 随机抽 50 条命中写成 docs/restate_check_{M}.csv，人工在 is_restate 列填 1/0；
     填好后再运行一次，脚本会算出正则命中的准确率
  3) 比较命中与未命中标题的 相关分、ŝ_P、ŝ_Q、d̂ 分布（Mann–Whitney U）+ 箱线图
  4) 若 C 导出了注意力（--attn B2=路径 --attn CAF=路径，parquet：hid, attn），比较两类标题的平均注意力

python eval/diag_restate.py --market US [--attn B2=results/attn_B2_US.parquet --attn CAF=results/attn_CAF_US.parquet]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import ROOT, SEED, art_dir, lang_of, load_headlines, results_dir  # noqa: E402

PATTERNS = {
    "en": [r"\b(rise|fall|jump|drop|gain|slide|move|climb|sink|soar|plunge|surge|tumble)s?\b.*\d+(\.\d+)?%",
           r"\bStock (Moves|Rises|Falls|Jumps|Drops|Soars|Plunges)\b",
           r"\b(shares?|stock) (are |is )?(up|down|higher|lower)\b.*\d+(\.\d+)?%"],
    "zh": [r"(涨|跌)(停|幅)?.*\d+(\.\d+)?%", r"收(涨|跌)", r"(涨停|跌停)"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", required=True)
    ap.add_argument("--attn", action="append", default=[], help="模型名=注意力 parquet 路径（hid, attn）")
    a = ap.parse_args()
    lang = lang_of(a.market)
    hl = load_headlines(a.market)
    rx = re.compile("|".join(f"(?:{p})" for p in PATTERNS[lang]), re.I)
    hl["restate"] = hl.text.map(lambda t: bool(rx.search(t)))
    cpx = pd.read_parquet(art_dir(a.market) / "complexity.parquet")
    df = hl.merge(cpx, on="hid")
    df[df.restate][["hid", "ticker", "date", "text"]].to_parquet(art_dir(a.market) / "restate_hits.parquet", index=False)
    out = {"n_headlines": len(df), "n_hits": int(df.restate.sum()), "hit_rate": float(df.restate.mean())}

    # 人工抽查
    chk = ROOT / "docs" / f"restate_check_{a.market}.csv"
    if not chk.exists():
        chk.parent.mkdir(exist_ok=True)
        df[df.restate].sample(min(50, df.restate.sum()), random_state=SEED)[["hid", "text"]] \
            .assign(is_restate="").to_csv(chk, index=False, encoding="utf-8-sig")
        print(f"→ 请人工填写 {chk} 的 is_restate 列（1=确实只是复述股价，0=不是），然后重新运行")
    else:
        c = pd.read_csv(chk)
        filled = pd.to_numeric(c.is_restate, errors="coerce").dropna()
        if len(filled):
            out["regex_precision"] = float(filled.mean())
            out["n_checked"] = int(len(filled))

    # 复杂度分布比较
    cols = ["relevance", "s_hat_P", "s_hat_Q", "d_hat"]
    stats = []
    for c in cols:
        x, y = df.loc[df.restate, c], df.loc[~df.restate, c]
        p = mannwhitneyu(x, y).pvalue if len(x) and len(y) else float("nan")
        stats.append(dict(var=c, mean_hit=x.mean(), median_hit=x.median(), mean_other=y.mean(),
                          median_other=y.median(), mwu_p=p))
    st = pd.DataFrame(stats)
    st.to_csv(results_dir() / f"diag5_restate_{a.market}.csv", index=False)
    print(st.round(4).to_string(index=False))

    # 注意力比较
    for spec in a.attn:
        name, path = spec.split("=", 1)
        at = pd.read_parquet(path).groupby("hid").attn.mean().rename("attn")
        m = df.merge(at, left_on="hid", right_index=True)
        out[f"attn_{name}"] = {"restate": float(m.loc[m.restate, "attn"].mean()),
                               "other": float(m.loc[~m.restate, "attn"].mean())}
    (results_dir() / f"diag5_restate_{a.market}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
        for ax, c in zip(axes, cols):
            ax.boxplot([df.loc[df.restate, c], df.loc[~df.restate, c]], showfliers=False)
            ax.set_xticks([1, 2], ["复述股价", "其他"])
            ax.set_title(c)
        fig.suptitle(f"{a.market}：复述股价类标题的复杂度分布")
        fig.tight_layout()
        fig.savefig(results_dir() / f"diag5_restate_{a.market}.png", dpi=150)
    except Exception as e:
        print("画图失败：", e)


if __name__ == "__main__":
    main()
