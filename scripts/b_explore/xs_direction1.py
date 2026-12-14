"""方向一：大模型新闻信号做截面收益预测（CMIN-US）。

规则（运行前固定）：
- 样本：股票-日，当日至少 1 条相关分 >= 5 的新闻；
- 目标：T1 = d 日收盘 -> d+1 日收盘的截面超额收益（可能含盘后新闻，偏乐观）；
        T2 = d+1 日收盘 -> d+2 日收盘（保守口径，跳过一天）；
- 划分：训练 2018-2020 拟合；验证 2021-01~05 选超参（按验证期日均 Rank IC）；测试 2021-06~12 只评估一次；
- 评估：日均 Rank IC 及 t 值、多空组合（前/后三分之一，等权）日均收益、年化夏普、换手、
        按单边 5 个基点扣成本后的夏普；与零样本情绪的日 IC 差做配对 t 检验。
"""
import sys, json
import numpy as np, pandas as pd, torch
from torch import nn
from scipy.stats import spearmanr, ttest_1samp, ttest_rel
from sklearn.linear_model import Ridge

S = "/private/tmp/claude-501/s/520510289823/scratchpad"
EMB = "/private/tmp/claude-501/s/338313745105/scratchpad/sn/emb/artifacts/US/emb/gte.npy"
IDX = "/private/tmp/claude-501/s/338313745105/scratchpad/sn/emb/artifacts/US/emb/hid_index.json"
COST = 5e-4

# ---------- 1. 股票-日特征 ----------
h = pd.read_parquet(f"{S}/a_data/artifacts/US/headlines.parquet", columns=["hid", "ticker", "date"]).merge(
    pd.read_parquet(f"{S}/b15local/artifacts/US/complexity.parquet"), on="hid")
h = h[h.relevance >= 5].copy()
h["sent"] = h.p0_up - h.p0_down
h["sent_q"] = np.where(h.called == 1, h.q1_up - h.q1_down, h.sent)
h["w"] = 1 - h.s_hat_Q.clip(0, 1)                       # 复杂度感知：低歧义权重大（事先设定）
h["ws"] = h.w * h.sent
key = ["ticker", "date"]
d = h.groupby(key).agg(sent=("sent", "mean"), sent_q=("sent_q", "mean"), ws=("ws", "sum"), w=("w", "sum"),
                       sq=("s_hat_Q", "mean"), sp=("s_hat_P", "mean"), dh=("d_hat", "mean"),
                       rel=("relevance", "mean"), n=("hid", "size"), sent_sd=("sent", "std")).reset_index()
d["sent_cw"] = d.ws / d.w.clip(lower=1e-6); d["sent_sd"] = d.sent_sd.fillna(0); d["lnn"] = np.log(d.n)

pr = pd.read_parquet(f"{S}/a_data/artifacts/US/prices.parquet",
                     columns=["ticker", "date", "p_close", "p_high", "p_low"]).sort_values(key)
g = pr.groupby("ticker").p_close
for k in range(5):
    pr[f"r_l{k}"] = g.shift(k)                           # r_l0 = d 日收益（d 日收盘已知）
pr["mom5"] = sum(pr[f"r_l{k}"] for k in range(5)); pr["vol5"] = sum(pr[f"r_l{k}"].abs() for k in range(5)) / 5
pr["hl"] = pr.p_high - pr.p_low
pr["T1"] = g.shift(-1); pr["T2"] = g.shift(-2)
x = d.merge(pr, on=key).dropna(subset=["T1", "T2", "r_l4"]).reset_index(drop=True)
for t in ("T1", "T2"):
    x[t] = x[t] - x.groupby("date")[t].transform("mean")   # 截面超额收益
x["period"] = np.where(x.date < "2021-01-01", "train", np.where(x.date < "2021-06-01", "val", "test"))

# GTE：每个股票-日的标题向量均值
emb = np.load(EMB, mmap_mode="r"); row = json.load(open(IDX))
x["k"] = np.arange(len(x)); hk = h.merge(x[key + ["k"]], on=key)
G = np.zeros((len(x), 1024), np.float32); cnt = np.zeros(len(x), np.float32)
rows = hk.hid.map(row).values; ks = hk.k.values; o = np.argsort(rows); rows, ks = rows[o], ks[o]
for i in range(0, len(rows), 50000):
    np.add.at(G, ks[i:i + 50000], np.asarray(emb[rows[i:i + 50000]], np.float32))
    np.add.at(cnt, ks[i:i + 50000], 1)
G /= cnt[:, None]

PRICE = [f"r_l{k}" for k in range(5)] + ["mom5", "vol5", "hl"]
LLM = ["sent", "sent_q", "rel", "lnn", "sent_sd"]
CPX = ["sq", "sp", "dh", "sent_cw"]
sp = {p: (x.period == p).values for p in ("train", "val", "test")}


def zscore_by_day(a):
    df = pd.DataFrame(a); grp = x.date.values
    return ((df - df.groupby(grp).transform("mean")) / df.groupby(grp).transform("std").replace(0, 1)).fillna(0).values


def target_rank(t):
    return (x.groupby("date")[t].rank(pct=True) - 0.5).values


# ---------- 2. 评估 ----------
def evaluate(sig, t, part="test"):
    df = pd.DataFrame({"date": x.date, "ticker": x.ticker, "s": sig, "y": x[t]})[sp[part]]
    ics, ls, legs, prev = [], [], [], None
    for dt, gg in df.groupby("date"):
        if len(gg) < 10:
            continue
        ics.append(spearmanr(gg.s, gg.y).correlation)
        q = gg.s.rank(pct=True); L, Sh = set(gg.ticker[q > 2 / 3]), set(gg.ticker[q <= 1 / 3])
        ls.append(gg.y[q > 2 / 3].mean() - gg.y[q <= 1 / 3].mean())
        if prev is not None:
            to = (len(L ^ prev[0]) / max(len(L), 1) + len(Sh ^ prev[1]) / max(len(Sh), 1)) / 2
        else:
            to = 1.0
        legs.append(to); prev = (L, Sh)
    ics, ls, to = np.array(ics), np.array(ls), np.array(legs)
    net = ls - 2 * COST * to                                 # 多空两腿、单边成本
    sh = lambda r: r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
    return dict(IC=ics.mean(), IC_t=ttest_1samp(ics, 0).statistic, LS_bp=ls.mean() * 1e4,
                Sharpe=sh(ls), turnover=to.mean(), Sharpe_net=sh(net), _ics=ics)


# ---------- 3. 模型 ----------
def ridge(cols_or_X, t):
    X = zscore_by_day(cols_or_X if isinstance(cols_or_X, np.ndarray) else x[cols_or_X].values)
    y = target_rank(t); best = None
    for a in (1, 10, 100, 1e3, 1e4, 1e5):
        m = Ridge(alpha=a).fit(X[sp["train"]], y[sp["train"]]); s = m.predict(X)
        v = evaluate(s, t, "val")["IC"]
        if best is None or v > best[0]:
            best = (v, s, a)
    return best[1], f"alpha={best[2]:g}"


def mlp(X, t, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.tensor(zscore_by_day(X), dtype=torch.float32); y = torch.tensor(target_rank(t), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    tr = np.where(sp["train"])[0]; best, bad, state = -9, 0, None
    for ep in range(60):
        net.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]; loss = ((net(X[b]).squeeze(1) - y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            s = net(X).squeeze(1).numpy()
        v = evaluate(s, t, "val")["IC"]
        if v > best:
            best, bad, state, keep = v, 0, {k: w.clone() for k, w in net.state_dict().items()}, s
        else:
            bad += 1
            if bad >= 8:
                break
    return keep


Gp = np.c_[G, x[PRICE].values]
results = {}
for t in ("T1", "T2"):
    sigs = {
        "B0 一日反转（-当日收益）": (-x.r_l0.values, "无参数"),
        "B1 五日动量": (x.mom5.values, "无参数"),
        "B2 价格特征岭回归": ridge(PRICE, t),
        "B3 零样本情绪 P0": (x.sent.values, "无参数"),
        "B4 零样本情绪（按需思考）": (x.sent_q.values, "无参数"),
        "M1 复杂度加权情绪（1-ŝ_Q）": (x.sent_cw.values, "无参数，事先设定"),
        "M2 岭回归：价格+大模型特征": ridge(PRICE + LLM, t),
        "M3 岭回归：价格+大模型+复杂度": ridge(PRICE + LLM + CPX, t),
        "M4 岭回归：GTE 向量+价格": ridge(Gp, t),
    }
    for name, cols in [("M5 MLP：GTE+价格+大模型", np.c_[Gp, x[LLM].values]),
                       ("M6 MLP：GTE+价格+大模型+复杂度", np.c_[Gp, x[LLM + CPX].values])]:
        sigs[name] = (np.mean([mlp(cols, t, s) for s in (0, 1, 2)], 0), "3 种子平均，验证 IC 早停")
    base = evaluate(sigs["B3 零样本情绪 P0"][0], t)["_ics"]
    out = []
    for name, (s, note) in sigs.items():
        v, te = evaluate(s, t, "val"), evaluate(s, t, "test")
        p = ttest_rel(te["_ics"], base).pvalue if name != "B3 零样本情绪 P0" else np.nan
        out.append(dict(模型=name, 验证IC=round(v["IC"], 4), 测试IC=round(te["IC"], 4), IC_t=round(te["IC_t"], 2),
                        多空bp每日=round(te["LS_bp"], 1), 夏普=round(te["Sharpe"], 2), 换手=round(te["turnover"], 2),
                        扣成本夏普=round(te["Sharpe_net"], 2), 对B3的IC差p=None if np.isnan(p) else round(p, 3), 备注=note))
    results[t] = out
    print(f"\n===== 目标 {t}（{'d→d+1，可能含盘后新闻' if t=='T1' else 'd+1→d+2，保守口径'}）  股票-日样本 {len(x)}，测试期 {sp['test'].sum()}")
    pd.set_option("display.width", 260); print(pd.DataFrame(out).to_string(index=False))
json.dump(results, open(sys.argv[1], "w"), ensure_ascii=False, indent=1, default=float)
