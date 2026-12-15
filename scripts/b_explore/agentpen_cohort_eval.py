"""按登记第 4 节评估。"""
import glob, json, sys, numpy as np, pandas as pd
from sklearn.metrics import matthews_corrcoef as mcc, roc_auc_score, accuracy_score
R = '/private/tmp/claude-501/s/338313745105/scratchpad/rep/results'
MODELS = ['b2', 'caf', 'b6', 'a6']; NAME = {'b2': 'B2', 'caf': 'CAF', 'b6': 'B6', 'a6': 'A6'}
res = {}
for M in sys.argv[1].split(','):
    res[M] = {}
    for sp in ('val', 'test'):
        preds, rows = {}, []
        for m in MODELS:
            fs = sorted(glob.glob(f'{R}/*_{M}_APC_{m}_s*/{sp}_predictions.csv'))
            ps = [pd.read_csv(f).sort_values('sid').reset_index(drop=True) for f in fs]
            assert len(ps) == 3 and all((p.sid == ps[0].sid).all() for p in ps), (M, m, len(ps))
            y = ps[0].y.values
            accs = [accuracy_score(y, p.prediction) for p in ps]; mccs = [mcc(y, p.prediction) for p in ps]
            vote = (np.mean([p.prediction for p in ps], 0) >= .5).astype(int); pbar = np.mean([p.p_up for p in ps], 0)
            preds[m] = vote
            rows.append(dict(模型=NAME[m], ACC均值=np.mean(accs), ACC标准差=np.std(accs, ddof=1), MCC均值=np.mean(mccs),
                             MCC标准差=np.std(mccs, ddof=1), 投票ACC=accuracy_score(y, vote), 投票MCC=mcc(y, vote),
                             平均概率AUC=roc_auc_score(y, pbar), 预测上涨率=np.mean([p.prediction.mean() for p in ps])))
        rows.append(dict(模型='永远预测上涨', 投票ACC=y.mean(), 投票MCC=0.0))
        tab = pd.DataFrame(rows)
        cmp = []
        if sp == 'test':
            rng = np.random.default_rng(2026); n = len(y); idx = [rng.integers(0, n, n) for _ in range(1000)]
            for o in ('b2', 'b6', 'a6'):
                d0 = mcc(y, preds['caf']) - mcc(y, preds[o])
                ds = np.array([mcc(y[i], preds['caf'][i]) - mcc(y[i], preds[o][i]) for i in idx])
                cmp.append(dict(比较=f'CAF − {NAME[o]}', 投票MCC差=d0, 区间下=np.quantile(ds, .025), 区间上=np.quantile(ds, .975),
                                单侧p=(1 + (ds <= 0).sum()) / 1001))
            cmp = pd.DataFrame(cmp).sort_values('单侧p'); k = len(cmp)
            adj = np.maximum.accumulate([min(1, p * (k - i)) for i, p in enumerate(cmp.单侧p)]); cmp['Holm_p'] = adj
            cmp = cmp.sort_index()
        res[M][sp] = dict(n=int(len(y)), up_rate=float(y.mean()), table=tab.round(4).to_dict('records'),
                          compare=cmp.round(4).to_dict('records') if len(cmp) else [])
        print(f'\n== {M} {sp} n={len(y)} 上涨比例={y.mean():.3f}'); print(tab.round(4).to_string(index=False))
        if len(cmp): print(cmp.round(4).to_string(index=False))
json.dump(res, open(f'{R}/../eval_{sys.argv[1].replace(",", "_")}.json', 'w'), ensure_ascii=False, indent=1)
