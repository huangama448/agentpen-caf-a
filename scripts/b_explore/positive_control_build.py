"""阳性对照：在 US 论文规模样本上植入已知信号（只用于检验代码，不进入任何结论）。
price：最后一步（T 日）收盘特征 += 0.03 × (2y − 1)。
text ：每只股票选两条早于该股所有样本、且不在任何样本中的标题作"标记"；上涨样本第 1 个槽位放标记 A，下跌放标记 B。"""
import numpy as np, pandas as pd, os
from sklearn.metrics import roc_auc_score
S='/private/tmp/claude-501/s/338313745105/scratchpad'
s=pd.read_parquet(f'{S}/rep/US/samples.parquet')
h=pd.read_parquet(f'{S}/rep/US/headlines.parquet',columns=['hid','ticker','date'])
def mk(name, df):
    d=f'{S}/rep_pc/{name}/US'; os.makedirs(d,exist_ok=True)
    for f in ('headlines.parquet','complexity.parquet','emb'):
        if not os.path.lexists(f'{d}/{f}'): os.symlink(os.path.realpath(f'{S}/rep/US/{f}'),f'{d}/{f}')
    df.to_parquet(f'{d}/samples.parquet',index=False)
# price
pc=s.copy(); pf=np.stack(pc.price_feat.values).astype(np.float32); pf[:,12]+=0.03*(2*pc.y.values-1)
pc['price_feat']=list(pf); mk('price',pc)
print('价格信号单独的 AUC（参考上限）', round(roc_auc_score(pc.y,pf[:,12]),3))
# text
used=set(np.concatenate(s.hids.values)); tc=s.copy(); H=[];M=[];D=[]
mark={}
for t,g in s.groupby('ticker'):
    c=h[(h.ticker==t)&(h.date<=g['T'].min())].copy(); c['u']=c.hid.isin(used); c=c.sort_values(['u','date'])
    assert len(c)>=2,t; mark[t]=(c.hid.iloc[0],c.hid.iloc[1])
for r in tc.itertuples():
    hids=np.array(r.hids,dtype=object).copy(); day=np.array(r.day_idx).copy(); m=np.array(r.mask).copy()
    mk_=mark[r.ticker][0 if r.y==1 else 1]
    for j in range(1,10):
        if hids[j] in mark[r.ticker]: hids[j]=''; day[j]=0; m[j]=0   # 去掉与标记重复的槽位
    hids[0]=mk_; day[0]=4; m[0]=1
    H.append(hids.astype(str)); D.append(day.astype(np.int8)); M.append(m.astype(np.int8))
tc['hids']=H; tc['day_idx']=D; tc['mask']=M; mk('text',tc)
print('标记对数', len(mark), '样本', tc.split.value_counts().to_dict())
