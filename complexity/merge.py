"""7.7 节：合并成接口文件 artifacts/{M}/complexity.parquet（12.2 节字段，不得改名）。

  hid, relevance, s_hat_P, s_hat_Q, d_hat, p0_up, p0_down, p0_unc,
  called, q1_up, q1_down, q1_unc, source

约定（写进 docs/interfaces.md 告诉 C）：
  - c_k = [s_hat_P, s_hat_Q, d_hat, relevance/10]
  - δ_k：called=1 时 = q1_*（思考后方向，独热）；called=0 时 q1_* 直接填成 p0_*，C 可以统一用 q1_* 作 δ_k
  - source = "true"：该标题在采样子集里（有真实复杂度标签，可用于 3 级降级）；否则 "probe"。
    s_hat_* / d_hat 一律是探针输出（子集训练标题为折外预测），不会用真实值替换。

python complexity/merge.py --market US [--no-think]   # --no-think = ρ=0（1 级降级或消融 A7）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import art_dir, git_commit, llm_dir, load_headlines  # noqa: E402

COLS = ["hid", "relevance", "s_hat_P", "s_hat_Q", "d_hat", "p0_up", "p0_down", "p0_unc",
        "called", "q1_up", "q1_down", "q1_unc", "source"]


def check(df: pd.DataFrame, n_headlines: int) -> None:
    assert list(df.columns) == COLS, df.columns
    assert len(df) == n_headlines and df.hid.is_unique, "行数应等于标题数且 hid 唯一"
    num = df.drop(columns=["hid", "source"])
    assert not num.isna().any().any(), num.isna().sum()[lambda s: s > 0]
    for c in ["s_hat_P", "s_hat_Q", "d_hat", "p0_up", "p0_down", "p0_unc"]:
        assert df[c].between(0, 1).all(), c
    assert np.allclose(df[["p0_up", "p0_down", "p0_unc"]].sum(1), 1, atol=1e-3)
    assert np.allclose(df[["q1_up", "q1_down", "q1_unc"]].sum(1), 1, atol=1e-3)
    assert df.called.isin([0, 1]).all() and df.source.isin(["probe", "true"]).all()
    assert df.relevance.between(0, 10).all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", required=True)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--no-think", action="store_true", help="ρ=0：called 全为 0，δ 用 P0")
    ap.add_argument("--out", default=None, help="默认 artifacts/{M}/complexity.parquet；A7 可另存 complexity_rho0.parquet")
    a = ap.parse_args()
    d = llm_dir(a.market, a.tag)
    hl = load_headlines(a.market)[["hid"]]
    df = (hl.merge(pd.read_parquet(d / "relevance.parquet")[["hid", "relevance"]], on="hid", how="left")
            .merge(pd.read_parquet(d / "probe.parquet"), on="hid", how="left")
            .merge(pd.read_parquet(d / "p0.parquet")[["hid", "p0_up", "p0_down", "p0_unc"]], on="hid", how="left"))
    tb_p = d / "think_budget.parquet"
    if a.no_think or not tb_p.exists():
        if not a.no_think:
            print("! 没有 think_budget.parquet，按 ρ=0 处理")
        df["called"] = 0
        for k in ["up", "down", "unc"]:
            df[f"q1_{k}"] = np.nan
    else:
        tb = pd.read_parquet(tb_p)[["hid", "called", "q1_up", "q1_down", "q1_unc"]]
        df = df.merge(tb, on="hid", how="left")
        df["called"] = df["called"].fillna(0).astype(int)
    for k in ["up", "down", "unc"]:
        m = df.called == 0
        df.loc[m, f"q1_{k}"] = df.loc[m, f"p0_{k}"]
    sub = set(pd.read_parquet(d / "subset.parquet").hid) if (d / "subset.parquet").exists() else set()
    df["source"] = np.where(df.hid.isin(sub), "true", "probe")
    df = df[COLS]
    check(df, len(hl))
    out = Path(a.out) if a.out else art_dir(a.market) / "complexity.parquet"
    df.to_parquet(out, index=False)
    print(f"✔ {out}  行数 {len(df)}，called={df.called.sum()}（{df.called.mean():.2%}），source=true {len(sub)}，"
          f"commit {git_commit()}")
    print("交接消息模板：", f"[B] complexity.parquet {a.market}：{out}，{len(df)} 行，commit {git_commit()}")


if __name__ == "__main__":
    main()
