"""Paired, null-centered bootstrap tests for the original probe table."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from sklearn.metrics import roc_auc_score as auc

O=Path(__file__).resolve().parents[1]/'results/probe_ext'
def holm(p):
    p=np.asarray(p)
    j=np.argsort(p)
    return np.minimum(1,np.maximum.accumulate(p[j]*np.arange(len(p),0,-1)))[np.argsort(j)]

def boot(y,scores):
    ranks=[np.unique(x,return_inverse=True)[1] for x in scores]
    rng=np.random.default_rng(0)
    out=[]
    while len(out)<2000:
        w=np.bincount(rng.integers(len(y),size=len(y)),minlength=len(y))
        pos=w*y
        neg=w-pos
        den=pos.sum()*neg.sum()
        if den==0:continue
        row=[]
        for r in ranks:
            a=np.bincount(r,weights=neg)
            row.append(np.bincount(r,weights=pos)@(a.cumsum()-a*.5)/den)
        out.append(row)
    return np.array(out).T

if __name__=='__main__':
    rows=[]
    for a in json.loads((O/'probe_ext.json').read_text(encoding='utf8'))['main']:
        m,t,l,s=[a[k] for k in ('market','target','layer','subset')]
        f=pd.read_csv(O/f'preds/{m}_{t}_L{l}_on_{m}.csv',float_precision='round_trip')
        if s=='val':f=f[f.split=='val']
        assert len(f)==a['n'] and f.hid.is_unique
        y=f.y.to_numpy()
        scores=f[['confidence','lr','mlp0','mlp1','mlp2']].values.T
        v=np.array([auc(y,x) for x in scores])
        assert np.allclose(v,[a['confidence'],a['lr']]+a['seeds'],rtol=0,atol=1e-10)
        b=boot(y,scores)
        for k,i,j in [('mlp_lr',slice(2,5),1),('lr_base',1,0),('mlp_base',slice(2,5),0)]:
            d=v[i].mean()-v[j].mean()
            u=np.atleast_2d(b[i]).mean(0)-np.atleast_2d(b[j]).mean(0)
            lo,hi=np.quantile(u,[.025,.975])
            assert np.allclose([d,lo,hi],[a[k][x] for x in ('delta','lo','hi')],rtol=0,atol=1e-10)
            p=(1+np.sum(abs(u-d)>=abs(d)))/2001
            rows.append([s,m,t,l,k,d,lo,hi,p])
    f=pd.DataFrame(rows,columns='subset market target layer contrast delta low high p'.split())
    f['global_p']=f.groupby('subset').p.transform(holm)
    f['family_p']=f.groupby(['subset','contrast']).p.transform(holm)
    f.to_csv(O/'holm.csv',index=False)
    lines=['# 附录 · 实验 2 的 Holm 校正','','每个子集分别对 24 个配置 × 3 种比较共 72 项控制家族错误率（α=0.05）。结论按 Holm 72 判定。Holm 24 为每种比较单独校正的敏感性结果。验证子集与主集重叠，仅作补充。','','从原始打分复核 AUROC 及逐项百分位区间。按标题配对有放回抽样 2,000 次，种子 0。MLP 先取各种子 AUROC 均值。双侧 p = (1 + 满足 |Δ*−Δ| ≥ |Δ| 的次数) / 2001。区间未经校正，p 值是事后补算的中心化自助法估计，最小可达 0.000500。']
    for s,sub in f.groupby('subset'):
        lines+=['','## '+s,'','|市场|目标|层|比较|Δ|原 95% 区间|原 p|Holm 72|Holm 24|结论|','|---|---|---|---|---|---|---|---|---|---|']
        for r in sub.itertuples():
            name={'mlp_lr':'MLP−LR','lr_base':'LR−基线','mlp_base':'MLP−基线'}[r.contrast]
            decision='不显著' if r.global_p>.05 else ('提高' if r.delta>0 else '降低')
            lines.append(f'|{r.market}|{r.target}|{r.layer}|{name}|{r.delta:+.4f}|[{r.low:+.4f}, {r.high:+.4f}]|{r.p:.6f}|{r.global_p:.6f}|{r.family_p:.6f}|{decision}|')
    (O/'table_main_holm.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(f.query("subset=='main' and global_p<=0.05").groupby('contrast').size())
