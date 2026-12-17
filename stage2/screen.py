"""Apply transparent candidate screens. Independent of target class counts."""
from prepare import ROOT,AP,US,CN,ALL,dump,save
from bisect import bisect_left,bisect_right
from datetime import date
from collections import Counter
from functools import lru_cache
import json, pandas as pd, numpy as np
from pathlib import Path
import argparse
@lru_cache(None)
def day(x):
    return date.fromisoformat(x).toordinal()
@lru_cache(None)
def iso(d):
    return date.fromordinal(d).isoformat()
def screen(ds):
    out=ROOT/ds
    targets=pd.read_csv(ROOT/'targets.csv',usecols=['dataset','split','start','end_exclusive'])
    df=targets[targets.dataset==ds]
    cuts=[day(d) for d in df.start]+[day(df.end_exclusive.iloc[-1])]
    phases=df.split.to_list()
    def split(d):
        return phases[bisect_right(cuts,d)-1] if cuts[0]<=d<cuts[-1] else 'outside'
    p=pd.read_parquet(out/'prices.parquet')
    # Headlines retain their publication day. Separate mappings below avoid reuse of a future date.
    h=pd.read_parquet(out/'headlines.parquet',columns=['ticker','date'])
    records=[]
    paper=[]
    hc={s:Counter(day(x) for x in g.date) for s,g in h.groupby('ticker')}
    for sym,ps in p.groupby('ticker'):
        qty=hc.get(sym,{})
        dates=list(map(day,ps.date))
        assert all(a<b for a,b in zip(dates,dates[1:]))
        # AgentPEN sec 3.1: features at T-4..T, y from T+1. Weekend assignment is a project convention.
        norm=ps.norm_ok.to_list()
        valid=ps.label_ok.to_list()
        y=ps.y.to_list()
        nums=[sum(qty.get(j,0) for j in range(dates[k-1]+1,d+1)) if k else 0 for k,d in enumerate(dates)]
        for k,t in enumerate(dates):
            if k<5 or split(t)=='outside' or not valid[k] or not all(norm[k-4:k+1]):continue
            d=dates[k+1]
            assert dates[k-5]<dates[k-4]<=t<d
            counts=nums[k-4:k+1]
            paper.append((sym,iso(t),iso(d),split(t),int(y[k]),iso(dates[k-5]),iso(dates[k-4]),sum(counts),sum(n>0 for n in counts),counts[-1],split(t)!=split(d)))
        # StockNet's public DataPipe: descending price scan, target D and [D-4,D);
        # the predecessor of the first price day supplies one extra price input.
        rel=ps.dropna(subset=['return_release'])
        ds_price=list(map(day,rel.date))
        for k,(d,mv) in enumerate(zip(ds_price,rel.return_release)):
            if split(d)=='outside': continue
            a=bisect_left(ds_price,d-4,0,k+1)
            if not a: continue
            ts=ds_price[a:k+1]
            # Source text on day j goes into the earliest bin with trading date > j.
            buckets=[0]*len(ts)
            for j in range(d-5,d):
                idx=bisect_right(ts,j)
                buckets[idx]=min(30,buckets[idx]+qty.get(j,0))
            records.append((sym,iso(ds_price[k-1]),iso(d),split(d),int(mv>1e-7),float(mv),iso(ds_price[a-1]),iso(d-5),
                len(ts),sum(n>0 for n in buckets),sum(buckets),not(-.005<=mv<.0055),all(buckets),split(ds_price[k-1])))
    f=pd.DataFrame(paper,columns=['ticker','T','D','split','y','prev_of_window','first_price','news_count','covered_days','last_day_count','cross_boundary'])
    g=pd.DataFrame(records,columns=['ticker','T','D','split','y','movement','first_price','first_news','days','covered_days','news_count','price_ok','coverage_ok','split_by_T'])
    for a in [f,g]:
        assert not a.duplicated(['ticker','D']).any() and (a['T']<a.D).all()
        a.insert(0,'sid',a.ticker+'|'+a.D)
    f['sid']=f.ticker+'|'+f['T']
    save(f,out/'paper_windows.parquet')
    f[['sid','ticker','T','D','split','y','news_count','covered_days','cross_boundary']].to_csv(
        out/'candidate_keys.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    save(g,out/'stocknet_audit.parquet')
    g=g[g.price_ok & g.coverage_ok].copy()
    save(g,out/'stocknet_candidate.parquet')
    g[['sid','ticker','T','D','split','y']].to_csv(out/'stocknet_candidate.csv',index=False)
    print(ds,'5 sessions',f.groupby('split').size().to_dict(),'StockNet',g.groupby('split').y.agg(['size','sum']).to_dict(),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('datasets',nargs='*',default=ALL)
    for m in ap.parse_args().datasets:screen(m)
