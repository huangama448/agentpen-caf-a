"""反推 AgentPEN 的 CMIN 样本规则：只对照论文表 1 的样本数和涨跌分布，不看任何模型结果。"""
import sys, numpy as np, pandas as pd
B='/private/tmp/claude-501/s/520510289823/scratchpad'
M=sys.argv[1]
TGT={'US':{'train':(5633,2935),'dev':(586,327),'test':(862,460)},'CN':{'train':(3506,1732),'dev':(821,387),'test':(1040,431)}}[M]
p=pd.read_parquet(f'{B}/a_data/artifacts/{M}/prices.parquet')
p['date']=pd.to_datetime(p.date); p=p.dropna(subset=['next_adjclose','prev_adjclose']).sort_values(['ticker','date'])
p['mv']=p.next_adjclose/p.adjclose-1
p['sp']=np.select([p.date<='2020-12-31',p.date<='2021-05-31',p.date<='2021-12-31'],['train','dev','test'],'x')
p=p[(p.sp!='x')&(p.date>='2018-01-01')]
h=pd.read_parquet(f'{B}/a_data/artifacts/{M}/headlines.parquet',columns=['hid','ticker','date'])
r=pd.read_parquet(f'{B}/b15local/artifacts/{M}/complexity.parquet',columns=['hid','relevance'])
h=h.merge(r,on='hid'); h['date']=pd.to_datetime(h.date)
# 标题映射到交易日：日期 <= 交易日 T 且 > 前一交易日（与 A 的 bisect_right 对齐方式一致）
rows=[]
for t,g in p.groupby('ticker'):
    ds=g.date.values; hh=h[h.ticker==t]
    if not len(hh): continue
    k=np.searchsorted(ds,hh.date.values,side='left')   # 第一个 >= 标题日期的交易日
    ok=k<len(ds); hh=hh[ok].assign(T=ds[k[ok]])
    agg=hh.groupby('T').agg(n=('hid','size'),n5=('relevance',lambda x:(x>=5).sum()),n8=('relevance',lambda x:(x>=8).sum()),rmax=('relevance','max'))
    rows.append(agg.assign(ticker=t))
a=pd.concat(rows).reset_index()
p=p.merge(a,left_on=['ticker','date'],right_on=['ticker','T'],how='left').fillna({'n':0,'n5':0,'n8':0,'rmax':-1})
# 窗口 L=5 内（T-4..T）的计数
for c in ('n','n5','n8'):
    p[c+'_w']=p.groupby('ticker')[c].transform(lambda x:x.rolling(5,min_periods=1).sum())
sn=(p.mv<=-0.005)|(p.mv>0.0055)
cond={
 '全部股票日':p.index==p.index,
 'T日有新闻':p.n>0,'T日有相关≥5':p.n5>0,'T日有相关≥8':p.n8>0,'T日rmax=10':p.rmax>=10,
 '窗口有新闻':p.n_w>0,'窗口相关≥5':p.n5_w>0,'窗口相关≥8':p.n8_w>0,
 '窗口每天都有新闻':p.groupby('ticker').n.transform(lambda x:(x>0).rolling(5,min_periods=5).sum())==5,
 '窗口每天都有相关≥5':p.groupby('ticker').n5.transform(lambda x:(x>0).rolling(5,min_periods=5).sum())==5,
 '窗口相关≥5至少10条':p.n5_w>=10,
}
scale=1 if M=='CN' else 110/p.ticker.nunique()
out=[]
for nm,c in cond.items():
    for th in (False,True):
        m=c&(sn if th else True); d=p[m]
        row={'规则':nm+(' + StockNet阈值' if th else '')}
        err=0
        for s,(n,u) in TGT.items():
            q=d[d.sp==s]; est=len(q)*scale
            row[f'{s}_n']=int(round(est)); row[f'{s}_up%']=round(100*q.y.mean(),1) if len(q) else np.nan
            err+=abs(np.log(max(est,1)/n))
        row['样本数偏差']=round(err,2); out.append(row)
o=pd.DataFrame(out).sort_values('样本数偏差')
tg={'规则':'论文表1'}; [tg.update({f'{s}_n':n,f'{s}_up%':round(100*u/n,1)}) for s,(n,u) in TGT.items()]
pd.set_option('display.width',250); print(M,'（US 按 110/106 放大到论文股票数）'); print(pd.concat([pd.DataFrame([tg]),o]).to_string(index=False))
