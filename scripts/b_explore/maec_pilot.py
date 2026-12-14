"""MAEC 小试验：控制历史波动率与公司身份后，便宜的文本特征有无增量。

规则（运行前固定）：
- 标签：电话会日期 t 之后 n 个交易日（t+1..t+n）日收益率标准差的对数，n = 3/7/15/30（Qin & Yang 2019 口径）；
- 划分（按时间）：训练 2015–2016，验证 2017，测试 2018；
- 基线：PEV（训练集全局均值）、STPEV（同一股票更早电话会标签的均值，缺失时用 PEV）、
        历史波动率（t-n..t-1 的对数标准差）、M0 岭回归（历史波动率 + 30 日历史波动率 + STPEV + SPY 历史波动率）；
- 文本：M1 = M0 + 便宜文本指标（句数、词数、平均句长、模糊词比例、数字比例、长词比例）；
        M2 = M1 + TF-IDF（1–2 gram，min_df=5）的岭回归；
- 超参（岭回归 alpha）只在验证集上选；测试集只评估一次；MSE 差用按电话会的配对自助法（2000 次）。
"""
import os, re, sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix

D = "/private/tmp/claude-501/s/338313745105/scratchpad/maec_dl/maec/MAEC_Dataset"
px = pd.read_parquet("/private/tmp/claude-501/s/338313745105/scratchpad/maec_px/close.parquet")
px.index = pd.to_datetime(px.index)
ret = np.log(px).diff()
HS = (3, 7, 15, 30)
HEDGE = set("may might could would approximately roughly about perhaps possibly probably likely unlikely uncertain uncertainty "
            "believe believes think appear appears seem seems depend depends depending assume assumption expect expects hope "
            "somewhat around estimate estimates potential potentially risk risks".split())

rows = []
for f in sorted(os.listdir(D)):
    date, tk = f.split("_", 1)
    t = pd.Timestamp(date); col = tk.replace(".", "-")
    if col not in ret.columns:
        continue
    r = ret[col].dropna()
    i = r.index.searchsorted(t, side="right")             # 第一个 > t 的交易日
    if i < 31 or i + 30 > len(r):
        continue
    rec = dict(call=f, ticker=tk, date=t)
    for n in HS:
        rec[f"y{n}"] = np.log(r.iloc[i:i + n].std() + 1e-8)
        rec[f"pv{n}"] = np.log(r.iloc[i - 1 - n:i - 1].std() + 1e-8)   # t-n..t-1（不含 t 当天）
    spy = ret["SPY"].dropna(); j = spy.index.searchsorted(t, side="right")
    for n in HS:
        rec[f"spy{n}"] = np.log(spy.iloc[j - 1 - n:j - 1].std() + 1e-8)
    txt = open(f"{D}/{f}/text.txt", encoding="utf-8", errors="ignore").read()
    sents = [s for s in txt.split("\n") if s.strip()]
    words = re.findall(r"[A-Za-z']+", txt.lower()); nw = max(len(words), 1)
    rec.update(text=txt, n_sent=np.log1p(len(sents)), n_word=np.log1p(nw), sent_len=nw / max(len(sents), 1),
               hedge=sum(w in HEDGE for w in words) / nw, digit=len(re.findall(r"\d+", txt)) / nw,
               longw=sum(len(w) >= 9 for w in words) / nw)
    rows.append(rec)
x = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
x["split"] = np.where(x.date.dt.year <= 2016, "train", np.where(x.date.dt.year == 2017, "val", "test"))
print("可用电话会", len(x), x.split.value_counts().to_dict(), "股票", x.ticker.nunique())
sp = {s: (x.split == s).values for s in ("train", "val", "test")}

TXT = ["n_sent", "n_word", "sent_len", "hedge", "digit", "longw"]
tfv = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50000, sublinear_tf=True, stop_words="english")
tf_tr = tfv.fit(x.text[sp["train"]]); TF = tfv.transform(x.text)


def boot(y, a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed); d = (y - a) ** 2 - (y - b) ** 2; n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    return d.mean(), (bs <= 0).mean() if d.mean() > 0 else (bs >= 0).mean()


res = []
for n in HS:
    y = x[f"y{n}"].values
    pev = y[sp["train"]].mean()
    st = np.full(len(x), np.nan)                           # STPEV：同股票更早电话会的标签均值
    for tk, g in x.groupby("ticker"):
        vals = []
        for k in g.index:
            st[k] = np.mean(vals) if vals else np.nan
            vals.append(y[k])
    x[f"st{n}"] = np.where(np.isnan(st), pev, st); x[f"has_st{n}"] = (~np.isnan(st)).astype(float)
    base = [f"pv{n}", "pv30", f"st{n}", f"has_st{n}", f"spy{n}"]

    def ridge(Xd, sparse=None):
        sc = StandardScaler().fit(Xd[sp["train"]]); Z = csr_matrix(sc.transform(Xd))
        if sparse is not None:
            Z = hstack([Z, sparse]).tocsr()
        best = None
        for a in (0.1, 1, 10, 100, 1000, 1e4):
            m = Ridge(alpha=a).fit(Z[sp["train"]], y[sp["train"]]); p = m.predict(Z)
            v = ((p[sp["val"]] - y[sp["val"]]) ** 2).mean()
            if best is None or v < best[0]:
                best = (v, p, a)
        return best[1], best[2]

    preds = {"PEV（全局均值）": np.full(len(x), pev), "STPEV（同股票历史均值）": x[f"st{n}"].values,
             "历史波动率 pv": x[f"pv{n}"].values}
    preds["M0 岭回归：pv+STPEV+市场"], a0 = ridge(x[base].values)
    preds["M1 M0+便宜文本指标"], a1 = ridge(x[base + TXT].values)
    preds["M2 M1+TF-IDF"], a2 = ridge(x[base + TXT].values, TF)
    preds["T 只用 TF-IDF+文本指标"], a3 = ridge(x[TXT].values, TF)
    yt = y[sp["test"]]
    for name, p in preds.items():
        pt = p[sp["test"]]
        row = dict(n=n, 模型=name, 验证MSE=round(((p[sp["val"]] - y[sp["val"]]) ** 2).mean(), 4),
                   测试MSE=round(((pt - yt) ** 2).mean(), 4))
        if name.startswith(("M1", "M2")):
            dm, pv = boot(yt, preds["M0 岭回归：pv+STPEV+市场"][sp["test"]], pt)
            row.update(相对M0改进=round(dm, 4), 自助p=round(pv, 3))
        res.append(row)
r = pd.DataFrame(res)
pd.set_option("display.width", 220)
print(r.to_string(index=False))
print("\n测试集平均（4 个窗口）\n" + r.groupby("模型", sort=False).测试MSE.mean().round(4).to_string())
r.to_json(sys.argv[1], force_ascii=False, orient="records", indent=1)
