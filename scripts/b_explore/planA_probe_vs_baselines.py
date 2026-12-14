"""方案 A 补充实验（不开 GPU）：探针 vs 简单基线；按需思考的成本–效果曲线；复杂度效度。"""
import sys, json, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

S = "/private/tmp/claude-501/s/520510289823/scratchpad"
BV = "/private/tmp/claude-501/s/338313745105/scratchpad/bv2"
OUT = sys.argv[1]
res = {}
pd.set_option("display.width", 220)


def ent(a):
    a = np.clip(a, 1e-9, 1); return -(a * np.log(a)).sum(1)


for m in ("US", "CN"):
    lab = pd.read_parquet(f"{BV}/x_{m}/artifacts/{m}/llm/main/labels.parquet")
    cx = pd.read_parquet(f"{S}/b15local/artifacts/{m}/complexity.parquet")
    hl = pd.read_parquet(f"{S}/b15local/artifacts/{m}/headlines.parquet", columns=["hid", "text"]) if m == "CN" else \
        pd.read_parquet(f"{S}/bundle/CAF_project/artifacts/US/headlines.parquet", columns=["hid", "text"])
    cx = cx.merge(hl, on="hid", how="left")
    cx["conf_unc"] = 1 - cx[["p0_up", "p0_down", "p0_unc"]].max(1)          # 不思考输出的不确定度（置信度路由）
    cx["p0_ent"] = ent(cx[["p0_up", "p0_down", "p0_unc"]].values)
    cx["length"] = cx.text.fillna("").str.len()
    cx["digits"] = cx.text.fillna("").str.count(r"\d") / cx.length.clip(lower=1)
    x = lab.merge(cx, on="hid")
    P = x[["P_up", "P_down", "P_unc"]].values; Q = x[["Q_up", "Q_down", "Q_unc"]].values
    x["flip"] = (P.argmax(1) != Q.argmax(1)).astype(int)                   # 思考改变了答案
    thrD = pd.read_csv(f"{BV}/x_{m}/results/probe_auroc_{m}.csv").query("target=='D' and selected")["median"].iloc[0]
    x["D_bin"] = (x.D > thrD + 1e-6).astype(int)
    x["D_top20"] = (x.D >= x.D.quantile(0.8)).astype(int)
    v = x[(x.split == "val") & x.D.notna()]
    print(f"\n===== {m}：标注子集 {len(x)}，验证部分 {len(v)}；思考改变答案比例 {v.flip.mean():.3f}")

    # 1) 探针 vs 简单基线（验证部分 AUROC）
    rows = []
    for tgt in ("D_bin", "D_top20", "flip"):
        r = {"目标": tgt, "正例率": round(v[tgt].mean(), 3)}
        for sc, name in [("d_hat", "D 探针 d̂"), ("s_hat_P", "SE_P 探针"), ("s_hat_Q", "SE_Q 探针"),
                         ("conf_unc", "不思考置信度"), ("p0_ent", "不思考熵"), ("length", "标题长度"), ("relevance", "相关分")]:
            r[name] = round(roc_auc_score(v[tgt], v[sc]), 3)
        rows.append(r)
    t1 = pd.DataFrame(rows); print("\n【1】AUROC（验证部分）\n" + t1.to_string(index=False))

    # 2) 成本–效果曲线：按全语料分位数定阈值，选中的标题用思考答案
    rows = []
    for sc, name in [("d_hat", "D 探针"), ("conf_unc", "置信度"), ("random", "随机")]:
        for rho in (0.01, 0.02, 0.05, 0.10, 0.20, 0.50):
            if sc == "random":
                sel = np.random.default_rng(0).random(len(v)) < rho
            else:
                sel = v[sc].values > cx[sc].quantile(1 - rho)
            final = np.where(sel, v[["Q_up", "Q_down", "Q_unc"]].values.argmax(1), v[["P_up", "P_down", "P_unc"]].values.argmax(1))
            fid = (final == v[["Q_up", "Q_down", "Q_unc"]].values.argmax(1)).mean()
            rows.append(dict(路由=name, ρ=rho, 实际思考比例=round(sel.mean(), 3), 覆盖改答案的比例=round(v.flip.values[sel].sum() / max(v.flip.sum(), 1), 3),
                             与全部思考一致率=round(fid, 3)))
    t2 = pd.DataFrame(rows)
    print(f"\n【2】成本–效果（全部不思考时一致率 {1 - v.flip.mean():.3f}，全部思考 = 1）\n" + t2.pivot(index="ρ", columns="路由", values=["实际思考比例", "覆盖改答案的比例", "与全部思考一致率"]).to_string())

    # 3) 效度：与简单文本特征、复述标题的关系（全语料，Spearman）
    rh = pd.read_parquet(f"{S}/b15local/artifacts/{m}/restate_hits.parquet")
    cx["restate"] = cx.hid.isin(set(rh.hid if "hid" in rh else rh.iloc[:, 0])).astype(int)
    corr = cx[["d_hat", "s_hat_P", "s_hat_Q", "conf_unc", "length", "digits", "relevance", "restate"]].corr(method="spearman").round(3)
    print("\n【3】Spearman 相关（全语料）\n" + corr.loc[["d_hat", "s_hat_P", "s_hat_Q"]].to_string())
    res[m] = {"auroc": t1.to_dict("records"), "cost_curve": t2.to_dict("records"), "corr": corr.to_dict()}
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=float)
