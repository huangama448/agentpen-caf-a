"""按 docs/prereg_caf_conditions.md 执行 CAF 适用条件分组分析。"""
import sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

S = "/private/tmp/claude-501/s/520510289823/scratchpad"
R = "/private/tmp/claude-501/s/338313745105/scratchpad/c3main/x"
OUT = sys.argv[1]
B = 2000

smp = pd.read_parquet(f"{S}/b15local/artifacts/US/samples.parquet")
cx = pd.read_parquet(f"{S}/b15local/artifacts/US/complexity.parquet").set_index("hid")
hl = pd.read_parquet(f"{S}/a_data/artifacts/US/headlines.parquet", columns=["hid", "ticker", "date"])
pr = pd.read_parquet(f"{S}/a_data/artifacts/US/prices.parquet", columns=["ticker", "date", "p_close"])
cx["sent"] = cx.p0_up - cx.p0_down

# ---- 条件变量 ----
rel, dis, sq = [], [], []
for h, m in zip(smp.hids, smp["mask"]):
    ids = [a for a, b in zip(h, m) if b == 1]
    c = cx.loc[ids]
    rel.append(c.relevance.mean()); sq.append(c.s_hat_Q.mean())
    dis.append(c.sent.std(ddof=0) if len(c) > 1 else 0.0)
smp["rel"], smp["disagree"], smp["sq"] = rel, dis, sq

hl = hl.merge(cx[["relevance"]], left_on="hid", right_index=True)
daily = hl[hl.relevance >= 5].groupby("date").size().sort_index()
dd = pd.to_datetime(daily.index); T = pd.to_datetime(smp["T"])
pos = dd.searchsorted(T, side="left") - 1                     # 严格早于 T 的最近有新闻日期
smp["mkt_news"] = np.where(pos >= 0, daily.values[np.clip(pos, 0, None)], np.nan)

pr["date"] = pd.to_datetime(pr.date)
mv = pr.assign(a=pr.p_close.abs()).groupby("date").a.mean().sort_index()
mv5 = mv.rolling(5).mean()                                     # 截至当日的 5 日均值
p2 = mv5.index.searchsorted(T, side="left") - 1                # T 之前的 5 个交易日
smp["mkt_vol"] = mv5.values[np.clip(p2, 0, None)]

VARS = ["rel", "mkt_news", "disagree", "sq", "mkt_vol"]
notes = {}
tr = smp[smp.split == "train"]
for v in VARS:
    q1, q2 = tr[v].quantile([1 / 3, 2 / 3]).values
    g = np.where(smp[v] <= q1, 0, np.where(smp[v] <= q2, 1, 2))
    share = np.bincount(g[smp.split == "train"], minlength=3) / len(tr)
    if share.min() < 0.15:                                      # 登记的并列处理
        rng = np.random.default_rng(0); jit = rng.random(len(smp)) * 1e-9
        r = smp[v] + jit; q1, q2 = r[smp.split == "train"].quantile([1 / 3, 2 / 3]).values
        g = np.where(r <= q1, 0, np.where(r <= q2, 1, 2)); notes[v] = "秩次切分（并列打散）"
    smp[f"g_{v}"] = g
    notes.setdefault(v, f"阈值 {q1:.4g} / {q2:.4g}")

# ---- 预测 ----
def load(model, part):
    ps = [pd.read_csv(f"{R}/US/{model}_{s}/{part}_predictions.csv") for s in range(3)]
    d = ps[0][["sid", "y"]].copy()
    d["vote"] = (sum(p.prediction for p in ps) >= 2).astype(int)
    d["pm"] = sum(p.p_up for p in ps) / 3
    return d.set_index("sid")


def mcc_counts(tp, tn, fp, fn):
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)


def analyse(part):
    M = {m: load(m, part) for m in ("CAF", "B2", "B6")}
    df = smp.set_index("sid").loc[M["CAF"].index].copy()
    df["y"] = M["CAF"].y
    for m in M:
        df[f"v_{m}"] = M[m].vote; df[f"p_{m}"] = M[m].pm
    dates = df["T"].values; ud, di = np.unique(dates, return_inverse=True)
    rng = np.random.default_rng(0); W = np.stack([np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud)) for _ in range(B)])
    rows, inter = [], []
    for v in VARS:
        deltas = {}
        for k, lab in enumerate(("低", "中", "高")):
            sel = (df[f"g_{v}"] == k).values; y = df.y.values[sel]; d_i = di[sel]
            cnt = {}
            for m in ("CAF", "B2", "B6"):
                p = df[f"v_{m}"].values[sel]
                C = np.zeros((len(ud), 4))
                for j, (a, b) in enumerate(((1, 1), (0, 0), (1, 0), (0, 1))):   # tp tn fp fn
                    C[:, j] = np.bincount(d_i, weights=((p == a) & (y == b)).astype(float), minlength=len(ud))
                cnt[m] = C
            point = {m: mcc_counts(*cnt[m].sum(0)) for m in cnt}
            boot = {m: mcc_counts(*(W @ cnt[m]).T) for m in cnt}
            for base in ("B2", "B6"):
                dpt = point["CAF"] - point[base]; dbs = boot["CAF"] - boot[base]
                deltas[(base, k)] = (dpt, dbs)
                p2 = 2 * min((dbs <= 0).mean(), (dbs >= 0).mean())
                try:
                    auc = roc_auc_score(y, df[f"p_CAF"].values[sel]) - roc_auc_score(y, df[f"p_{base}"].values[sel])
                except ValueError:
                    auc = np.nan
                rows.append(dict(条件=v, 组=lab, n=int(sel.sum()), 对比=f"CAF−{base}", MCC_CAF=round(float(point["CAF"]), 4),
                                 MCC_对比=round(float(point[base]), 4), Δ=round(float(dpt), 4),
                                 CI低=round(float(np.quantile(dbs, .025)), 4), CI高=round(float(np.quantile(dbs, .975)), 4),
                                 p=round(p2, 4), ΔAUC=round(float(auc), 4)))
        for base in ("B2", "B6"):
            (h, hb), (l, lb) = deltas[(base, 2)], deltas[(base, 0)]
            ib = hb - lb; p2 = 2 * min((ib <= 0).mean(), (ib >= 0).mean())
            inter.append(dict(条件=v, 对比=f"CAF−{base}", 高组Δ=round(float(h), 4), 低组Δ=round(float(l), 4),
                              交互=round(float(h - l), 4), CI低=round(float(np.quantile(ib, .025)), 4),
                              CI高=round(float(np.quantile(ib, .975)), 4), p=round(max(p2, 1 / B), 4)))
    r, it = pd.DataFrame(rows), pd.DataFrame(inter)
    o = np.argsort(it.p.values); adj = np.empty(len(it)); run = 0
    for rank, i in enumerate(o):
        run = max(run, min(1, it.p.values[i] * (len(it) - rank))); adj[i] = run
    it["Holm_p"] = adj.round(4)
    o = np.argsort(r.p.values); q = np.empty(len(r)); n = len(r); prev = 1
    for rank in range(n - 1, -1, -1):
        i = o[rank]; prev = min(prev, r.p.values[i] * n / (rank + 1)); q[i] = prev
    r["BH_q"] = q.round(4)
    return r, it


pd.set_option("display.width", 250)
print("分组阈值：", json.dumps(notes, ensure_ascii=False))
res = {}
for part, name in (("test", "测试集（主分析）"), ("val", "验证集（一致性检查，只描述）")):
    r, it = analyse(part)
    print(f"\n===== {name}：交互效应（高组 Δ − 低组 Δ）\n" + it.to_string(index=False))
    print(f"\n----- {name}：各组 Δ（描述）\n" + r.to_string(index=False))
    res[part] = {"interaction": it.to_dict("records"), "groups": r.to_dict("records")}
res["thresholds"] = notes
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1, default=float)
