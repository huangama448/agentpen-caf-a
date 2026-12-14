"""按 docs/prereg_holding_period.md 执行：复杂度与信号持有期。"""
import sys, json
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import spearmanr, ttest_1samp

S = "/private/tmp/claude-501/s/520510289823/scratchpad"
COST = 5e-4
key = ["ticker", "date"]
h = pd.read_parquet(f"{S}/a_data/artifacts/US/headlines.parquet", columns=["hid", "ticker", "date"]).merge(
    pd.read_parquet(f"{S}/b15local/artifacts/US/complexity.parquet"), on="hid")
h = h[h.relevance >= 5].copy(); h["sent"] = h.p0_up - h.p0_down
d = h.groupby(key).agg(sent=("sent", "mean"), dh=("d_hat", "mean"), sp=("s_hat_P", "mean"),
                       sq=("s_hat_Q", "mean"), n=("hid", "size")).reset_index()

pr = pd.read_parquet(f"{S}/a_data/artifacts/US/prices.parquet", columns=["ticker", "date", "p_close"])
pr["date"] = pd.to_datetime(pr.date); d["date"] = pd.to_datetime(d.date)
pr = pr.sort_values(key).reset_index(drop=True)
pr["ex"] = pr.p_close - pr.groupby("date").p_close.transform("mean")        # 等权市场超额收益
g = pr.groupby("ticker").ex
for k in range(1, 11):
    pr[f"e{k}"] = g.shift(-k)
pr["car2_5"] = sum(pr[f"e{k}"] for k in range(2, 6)); pr["car2_10"] = sum(pr[f"e{k}"] for k in range(2, 11))
gp = pr.groupby("ticker").p_close
pr["pvol"] = sum(gp.shift(k).abs() for k in range(5)) / 5
x = d.merge(pr, on=key).dropna(subset=["car2_10", "pvol"]).reset_index(drop=True)
x["period"] = np.where(x.date < "2021-01-01", "train", np.where(x.date < "2021-06-01", "val", "test"))
x["sent_z"] = (x.sent - x.sent.mean()) / x.sent.std(); x["lnn"] = np.log(x.n); x["pvolp"] = x.pvol * 100
for c in ("dh", "sp", "sq"):
    x[f"H_{c}"] = (x[c] > x.groupby("date")[c].transform("median")).astype(int)
for c in ("e1", "car2_5", "car2_10"):
    x[c + "p"] = x[c] * 100
print(f"股票-日样本 {len(x)}，股票 {x.ticker.nunique()}，日期 {x.date.nunique()}")

import os
ONLY3=os.environ.get('ONLY3')=='1'
# ---------- 检验 1 ----------
rows = []
for dep, lab in ([] if ONLY3 else [("car2_5p", "CAR[d+2,d+5]（主）"), ("car2_10p", "CAR[d+2,d+10]"), ("e1p", "AR d+1（对照）")]):
    for c in ("dh", "sp", "sq"):
        f = f"{dep} ~ sent_z + sent_z:H_{c} + H_{c} + lnn + pvolp + C(ticker) + C(date)"
        m = smf.ols(f, data=x).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x.date)[0]})
        b, t, p2 = m.params[f"sent_z:H_{c}"], m.tvalues[f"sent_z:H_{c}"], m.pvalues[f"sent_z:H_{c}"]
        rows.append(dict(因变量=lab, 复杂度={"dh": "d̂", "sp": "ŝ_P", "sq": "ŝ_Q"}[c], 情绪β1=round(m.params["sent_z"], 4),
                         β1_t=round(m.tvalues["sent_z"], 2), 交互β2=round(b, 4), β2_t=round(t, 2),
                         单侧p=round(p2 / 2 if b > 0 else 1 - p2 / 2, 4)))
r1 = pd.DataFrame(rows)
for lab in (r1.因变量.unique() if len(r1) else []):                                     # Holm（三个复杂度变量）
    idx = r1.index[r1.因变量 == lab]; ps = r1.loc[idx, "单侧p"].values; o = np.argsort(ps); adj = np.empty(3); run = 0
    for rank, i in enumerate(o):
        run = max(run, min(1, ps[i] * (3 - rank))); adj[i] = run
    r1.loc[idx, "Holm_p"] = adj.round(4)
pd.set_option("display.width", 250)
print("\n【检验 1】面板回归（单位：百分点；β2 = 情绪 × 高复杂度）\n" + r1.to_string(index=False))

# ---------- 检验 2 ----------
r2 = []
for per in (() if ONLY3 else ("train", "val", "test", "all")):
    sub = x if per == "all" else x[x.period == per]
    for grp, lab in [(0, "低 d̂"), (1, "高 d̂")]:
        ss = sub[sub.H_dh == grp]; ics = {k: [] for k in range(1, 11)}
        for dt, gg in ss.groupby("date"):
            if len(gg) < 5:
                continue
            for k in range(1, 11):
                ics[k].append(spearmanr(gg.sent, gg[f"e{k}"]).correlation)
        row = dict(时期=per, 组=lab)
        cum = 0
        for k in range(1, 11):
            a = np.array(ics[k]); a = a[~np.isnan(a)]; cum += a.mean()
            row[f"IC{k}"] = round(a.mean(), 4)
            if k in (1, 5, 10):
                row[f"累计{k}"] = round(cum, 4)
        row["IC1_t"] = round(ttest_1samp(np.array(ics[1])[~np.isnan(ics[1])], 0).statistic, 2)
        r2.append(row)
r2 = pd.DataFrame(r2)
print("\n【检验 2】情绪与第 h 日超额收益的日均 Rank IC（按 d̂ 分组）\n" + r2.to_string(index=False))

# ---------- 检验 3 ----------
dates = np.sort(pr.date.unique()); di = {pd.Timestamp(v): i for i, v in enumerate(dates)}
tick = np.sort(pr.ticker.unique()); ti = {v: i for i, v in enumerate(tick)}
R = np.full((len(dates), len(tick)), np.nan)
R[pr.date.map(di).values, pr.ticker.map(ti).values] = pr.ex.values


def strategy(hold_low, hold_high, skip=0):
    W = np.zeros_like(R)
    for dt, gg in x.groupby("date"):
        if len(gg) < 10:
            continue
        q = gg.sent.rank(pct=True); L = gg[q > 2 / 3]; Sh = gg[q <= 1 / 3]
        i0 = di[dt]
        for part, w in ((L, 1 / len(L)), (Sh, -1 / len(Sh))):
            for tk, hi in zip(part.ticker, part.H_dh):
                H = hold_high if hi else hold_low
                for k in range(1 + skip, 1 + skip + H):
                    if i0 + k < len(dates):
                        W[i0 + k, ti[tk]] += w / H
    gross = np.abs(W).sum(1); ok = gross > 0
    ret = np.nansum(W * np.nan_to_num(R), 1)
    dw = np.abs(np.diff(W, axis=0, prepend=0)).sum(1)
    r = np.where(ok, ret / (gross / 2 + 1e-12), np.nan); to = np.where(ok, dw / (gross + 1e-12), np.nan)
    net = r - 2 * COST * to                     # 换手按单位总敞口，两腿成本
    return pd.DataFrame({"date": dates, "r": r, "net": net, "to": to}).dropna()


sh = lambda v: v.mean() / v.std() * np.sqrt(252)
r3 = []
for skip, sk in ((0, "登记口径（d+1 起持有）"), (1, "未登记补充：跳过一天（d+2 起）")):
    for name, (lo, hi) in {"S1 全部 1 天": (1, 1), "S5 全部 5 天": (5, 5), "SC 低 d̂ 1 天/高 d̂ 5 天": (1, 5)}.items():
        res = strategy(lo, hi, skip)
        res["period"] = np.where(res.date < "2021-01-01", "train", np.where(res.date < "2021-06-01", "val", "test"))
        for per in ("train", "val", "test", "all"):
            s = res if per == "all" else res[res.period == per]
            r3.append(dict(口径=sk, 策略=name, 时期=per, 日均bp=round(s.r.mean() * 1e4, 2), t=round(ttest_1samp(s.r, 0).statistic, 2),
                           夏普=round(sh(s.r), 2), 换手=round(s.to.mean(), 3), 扣成本夏普=round(sh(s.net), 2)))
r3 = pd.DataFrame(r3)
print("\n【检验 3】重叠持有多空组合（等权超额收益）\n" + r3.to_string(index=False))
json.dump({"test1": r1.to_dict("records"), "test2": r2.to_dict("records"), "test3": r3.to_dict("records")},
          open(sys.argv[1], "w"), ensure_ascii=False, indent=1, default=float)
