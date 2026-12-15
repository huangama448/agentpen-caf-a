import sys, numpy as np, pandas as pd
B='/private/tmp/claude-501/s/520510289823/scratchpad'
M=sys.argv[1]
TGT={'US':{'train':(5633,2935),'dev':(586,327),'test':(862,460)},'CN':{'train':(3506,1732),'dev':(821,387),'test':(1040,431)}}[M]
p=pd.read_parquet(f'{B}/a_data/artifacts/{M}/prices.parquet'); p['date']=pd.to_datetime(p.date)
p=p.dropna(subset=['next_adjclose','prev_adjclose']).sort_values(['ticker','date'])
p['sp']=np.select([p.date<='2020-12-31',p.date<='2021-05-31',p.date<='2021-12-31'],['train','dev','test'],'x')
p=p[(p.sp!='x')&(p.date>='2018-01-01')]
h=pd.read_parquet(f'{B}/a_data/artifacts/{M}/headlines.parquet',columns=['hid','ticker','date']).merge(pd.read_parquet(f'{B}/b15local/artifacts/{M}/complexity.parquet',columns=['hid','relevance']),on='hid'); h['date']=pd.to_datetime(h.date)
rows=[]
for t,g in p.groupby('ticker'):
    ds=g.date.values; hh=h[h.ticker==t]; k=np.searchsorted(ds,hh.date.values,side='left'); ok=k<len(ds); hh=hh[ok].assign(T=ds[k[ok]])
    rows.append(hh.groupby('T').agg(n10=('relevance',lambda x:(x>=10).sum()),n9=('relevance',lambda x:(x>=9).sum())).assign(ticker=t))
p=p.merge(pd.concat(rows).reset_index(),left_on=['ticker','date'],right_on=['ticker','T'],how='left').fillna({'n10':0,'n9':0})
scale=1 if M=='CN' else 110/p.ticker.nunique()
print(M,'目标', {s:(n,round(100*u/n,1)) for s,(n,u) in TGT.items()})
for col in ('n9','n10'):
    for k in range(1,9):
        d=p[p[col]>=k]; print(f'T日相关≥{col[1:]} 至少{k}条', {s:(int(len(d[d.sp==s])*scale),round(100*d[d.sp==s].y.mean(),1)) for s in TGT})
