"""7.5 节 步骤四：训练生成前探针（隐藏状态 → 复杂度高/低）。

目标：SE_P、SE_Q、D 各自按训练子集中位数二值化（> 中位数 = 高）。
模型：StandardScaler + 逻辑回归（L2），C ∈ {0.01, 0.1, 1} 用 5 折交叉验证选，max_iter 2000。
选层：每个目标、每层分别训练，用验证子集（300 条）AUROC 选最好的层。
防泄漏：子集里 2,000 条训练标题的输出用 5 折折外预测。
输出：
  artifacts/{M}/llm/{tag}/probe.parquet   hid, s_hat_P, s_hat_Q, d_hat（全部标题）
  results/probe_auroc_{M}.csv              每层 × 每目标的验证 AUROC、选中层
  results/probe_scatter_{M}.png            验证子集"真实值–探针概率"散点

python complexity/probe.py --market US
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.common import SEED, llm_dir, results_dir  # noqa: E402

TARGETS = {"SE_P": "s_hat_P", "SE_Q": "s_hat_Q", "D": "d_hat"}


def binarize(v: pd.Series, med: float) -> np.ndarray:
    y = (v > med).astype(int).values
    if y.min() == y.max():  # 中位数等于最大值（大量并列）时改用 ≥
        y = (v >= med).astype(int).values
    return y


def fit_probe(X: np.ndarray, y: np.ndarray):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", max_iter=2000))
    gs = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1]}, cv=cv, scoring="roc_auc", n_jobs=-1)
    gs.fit(X, y)
    oof = cross_val_predict(gs.best_estimator_, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    return gs.best_estimator_, gs.best_params_["logisticregression__C"], oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", required=True)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--chunk", type=int, default=20000)
    a = ap.parse_args()
    d = llm_dir(a.market, a.tag)
    meta = json.loads((d / "hidden_meta.json").read_text())
    layers = meta["layers"]
    idx = pd.read_parquet(d / "hidden_index.parquet")
    row_of = dict(zip(idx.hid, idx.row))
    lab = pd.read_parquet(d / "labels.parquet")
    lab = lab[lab.hid.isin(row_of)].reset_index(drop=True)
    tr, va = lab[lab.split == "train"].reset_index(drop=True), lab[lab.split == "val"].reset_index(drop=True)
    r_tr, r_va = tr.hid.map(row_of).values, va.hid.map(row_of).values
    print(f"[{a.market}] 训练 {len(tr)}，验证 {len(va)}，层 {layers}")

    H = {l: np.load(d / f"hidden_L{l}.npy", mmap_mode="r") for l in layers}
    rows, best = [], {}
    for t in TARGETS:
        med = float(tr[t].median())
        y_tr, y_va = binarize(tr[t], med), binarize(va[t], med)
        if y_tr.min() == y_tr.max():
            print(f"  ! {t} 训练标签只有一类，跳过（检查采样结果）")
            continue
        for l in layers:
            X_tr, X_va = np.asarray(H[l][r_tr], np.float32), np.asarray(H[l][r_va], np.float32)
            est, C, oof = fit_probe(X_tr, y_tr)
            p_va = est.predict_proba(X_va)[:, 1]
            auc_va = roc_auc_score(y_va, p_va) if 0 < y_va.mean() < 1 else float("nan")
            auc_oof = roc_auc_score(y_tr, oof)
            rows.append(dict(target=t, layer=l, C=C, median=med, auroc_val=auc_va, auroc_oof_train=auc_oof,
                             pos_rate_train=y_tr.mean(), pos_rate_val=y_va.mean()))
            print(f"  {t:4s} L{l:<3d} C={C:<5} AUROC 验证 {auc_va:.3f} / 训练折外 {auc_oof:.3f}")
            key = auc_va if not np.isnan(auc_va) else auc_oof
            if t not in best or key > best[t]["key"]:
                best[t] = dict(key=key, layer=l, est=est, oof=oof, p_va=p_va)

    res = pd.DataFrame(rows)
    res["selected"] = [best.get(r.target, {}).get("layer") == r.layer for r in res.itertuples()]
    res.to_csv(results_dir() / f"probe_auroc_{a.market}.csv", index=False)
    print(res[res.selected][["target", "layer", "C", "auroc_val", "auroc_oof_train"]].to_string(index=False))
    low = res[res.selected & (res.auroc_val < 0.6)]
    if len(low):
        print("  ! 有探针验证 AUROC < 0.6，按第 14 节风险表处理")

    # ---- 对全部标题预测；子集训练标题换成折外预测
    n = len(idx)
    out = pd.DataFrame({"hid": idx.hid})
    for t, col in TARGETS.items():
        if t not in best:
            out[col] = np.nan
            continue
        b = best[t]
        Hl, pred = H[b["layer"]], np.empty(n, np.float32)
        for s in range(0, n, a.chunk):
            pred[s:s + a.chunk] = b["est"].predict_proba(np.asarray(Hl[s:s + a.chunk], np.float32))[:, 1]
        pred[r_tr] = b["oof"]
        out[col] = pred
    out.to_parquet(d / "probe.parquet", index=False)
    print(f"probe.parquet：{len(out)} 行")

    # ---- 散点图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
        fig, axes = plt.subplots(1, len(best), figsize=(4 * len(best), 3.6))
        for ax, (t, b) in zip(np.atleast_1d(axes), best.items()):
            ax.scatter(va[t], b["p_va"], s=8, alpha=0.5)
            ax.set_xlabel(f"真实 {t}")
            ax.set_ylabel("探针概率 P(高)")
            ax.set_title(f"{a.market} {t}  L{b['layer']}  AUROC={b['key']:.3f}")
        fig.tight_layout()
        fig.savefig(results_dir() / f"probe_scatter_{a.market}.png", dpi=150)
    except Exception as e:  # 画图失败不影响结果
        print("画图失败：", e)


if __name__ == "__main__":
    main()
