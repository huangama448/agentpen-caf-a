"""AgentPEN 样本规模复现（登记见 docs/prereg_agentpen_cohort.md）。
规则：目标日 T 当天（标题日期落在 (前一交易日, T]）至少 k 条相关分 >= 9 的标题。
k 只按训练集样本数对齐论文表 1（按股票数折算）选择，不看标签、不看任何模型结果。
输出 rep/{M}/samples.parquet（原 A 全量样本表的子集，行内容不变）。"""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
B = '/private/tmp/claude-501/s/520510289823/scratchpad'
S = '/private/tmp/claude-501/s/338313745105/scratchpad'
PAPER = {'US': dict(train=5633, val=586, test=862, stocks=110), 'CN': dict(train=3506, val=821, test=1040, stocks=300)}
REL, KMAX = 9, 40
out = {}
for M in ('US', 'CN'):
    s = pd.read_parquet(f'{B}/b15local/artifacts/{M}/samples.parquet')
    p = pd.read_parquet(f'{B}/a_data/artifacts/{M}/prices.parquet', columns=['ticker', 'date'])
    h = pd.read_parquet(f'{B}/b15local/artifacts/{M}/headlines.parquet', columns=['hid', 'ticker', 'date'])
    r = pd.read_parquet(f'{S}/bv2/x_{M}/artifacts/{M}/complexity.parquet', columns=['hid', 'relevance'])
    h = h.merge(r, on='hid', validate='1:1')
    h = h[h.relevance >= REL]
    cnt = []
    for t, g in p.groupby('ticker'):
        ds = np.sort(pd.to_datetime(g.date).values); hh = h[h.ticker == t]
        k = np.searchsorted(ds, pd.to_datetime(hh.date).values, side='left')  # 第一个 >= 标题日期的交易日
        ok = k < len(ds)
        cnt.append(pd.DataFrame({'ticker': t, 'T': ds[k[ok]]}).value_counts().rename('n').reset_index())
    cnt = pd.concat(cnt); cnt['T'] = pd.to_datetime(cnt['T']).dt.strftime('%Y-%m-%d')
    s = s.merge(cnt, on=['ticker', 'T'], how='left'); s['n'] = s.n.fillna(0).astype(int)
    nstock = s.ticker.nunique(); target = PAPER[M]['train'] * nstock / PAPER[M]['stocks']
    tr = s[s.split == 'train']
    cand = [(k, int((tr.n >= k).sum())) for k in range(1, KMAX + 1)]
    kbest = min(cand, key=lambda c: abs(np.log(max(c[1], 1) / target)))[0]
    sub = s[s.n >= kbest].drop(columns='n').reset_index(drop=True)
    d = Path(f'{S}/rep/{M}'); d.mkdir(parents=True, exist_ok=True)
    sub.to_parquet(d / 'samples.parquet', index=False)
    out[M] = dict(stocks=nstock, k=kbest, train_target=round(target), candidates=cand[:15],
                  counts=sub.split.value_counts().to_dict(), stocks_kept=int(sub.ticker.nunique()),
                  paper_scaled={x: round(PAPER[M][x] * nstock / PAPER[M]['stocks']) for x in ('train', 'val', 'test')})
    print(M, json.dumps(out[M], ensure_ascii=False))
json.dump(out, open(f'{S}/rep/cohort_summary.json', 'w'), ensure_ascii=False, indent=1)
