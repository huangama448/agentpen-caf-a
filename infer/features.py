"""Construct count statistics, no sampling, no training and no future text."""
import os,sys,json,zipfile,io
from pathlib import Path
import numpy as np,pandas as pd
from collections import defaultdict
HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get('STAGE2',HERE.parent/'stage2'))
C=Path(os.environ.get('CACHE',HERE/'cache'));C.mkdir(exist_ok=True,parents=True)
DATA=['AgentPEN-US','CMIN-US','CMIN-CN']
PH=['train','dev','test']
def groups(h, keys):
    return {t:(g.date.values.astype('datetime64[D]').astype('int32'),g[keys].to_numpy(dtype='int32')) for t,g in h.groupby('ticker')}
def inputs(ds):
    folder=BASE/ds
    h=pd.read_parquet(folder/'headlines.parquet',columns=['ticker','date']+(['source_file_date'] if ds==DATA[0] else []))
    h['public']=1
    src=[(['public'],groups(h,['public']))]
    meta={'public_rows':len(h)}
    if ds==DATA[0]:
        f=h[h.date<=h.source_file_date].copy()
        f['date']=f.source_file_date
        f['file_safe']=1
        src.append((['file_safe'],groups(f,['file_safe'])))
    else:
        home=Path(os.environ['CAF'])
        m=ds[-2:]
        hc=pd.read_parquet(home/'artifacts'/m/'headlines.parquet',columns=['ticker','date','hid'])
        with zipfile.ZipFile(home/'deliverables/b_handoff'/f'B_handoff_{m}.zip') as z:
            q=pd.read_parquet(io.BytesIO(z.read('complexity/'+m+'_relevance.parquet')),columns=['hid','relevance','parse_ok'])
        assert len(hc)==len(q) and q.relevance.between(0,10).all()
        x=hc.merge(q,on='hid',validate='one_to_one')
        assert len(x)==len(hc)
        x['clean']=1
        meta.update(clean_rows=len(x),parse_failed=int((x.parse_ok==0).sum()))
        for cut in [5,7,8,9,10]:
            name='q'+str(cut)
            x[name]=(x.relevance>=cut)&x.parse_ok.eq(1)
            meta[name]=int(x[name].sum())
        keys=['clean','q5','q7','q8','q9','q10']
        src.append((keys,groups(x,keys)))
    return src,meta

def days(a):
    return a.to_numpy(dtype='datetime64[D]').astype('int32')
def pack(ds):
    folder=BASE/ds
    news,meta=inputs(ds)
    p=pd.read_parquet(folder/'prices.parquet')
    a=pd.read_parquet(folder/'paper_windows.parquet')
    kept=[]
    for sym,p1 in p.groupby('ticker'):
        d=days(p1.date)
        adj=p1.adjclose.to_numpy()
        mv=np.r_[np.nan,adj[1:]/adj[:-1]-1]
        s=np.concatenate(([0],((mv<-.005)|(mv>=.0055)).astype(int).cumsum()))
        i=np.arange(5,len(d)-1)
        rec={'ticker':sym,'T':p1.date.values[i],'r':mv[i+1],'prev_pass':s[i+1]-s[i-4],
            'r_release':p1.return_release.values[i+1]}
        for keys,dct in news:
            hh,vals=dct.get(sym,(np.zeros(0,dtype=int),np.zeros((0,len(keys)),dtype=int)))
            # Prefix counts include calendar dates through each session T.
            first=int(d.min())-10
            grid=np.zeros((int(d.max())-first+1,len(keys)),dtype=np.int32)
            ok=(hh>=first)&(hh<=d.max())
            np.add.at(grid,hh[ok]-first,vals[ok])
            pref=grid.cumsum(axis=0)
            t=d[i]-first
            daily=pref[d-first]
            flow=np.diff(daily,axis=0,prepend=daily[0:1])
            mat=flow[i[:,None]-np.arange(5)]
            dated=grid[t[:,None]-np.arange(5)]
            for k,m in enumerate(keys):
                rec[m+'_T']=mat[:,0,k]
                rec[m+'_total']=mat[:,:,k].sum(axis=1)
                rec[m+'_min']=mat[:,:,k].min(axis=1)
                rec[m+'_days']=(mat[:,:,k]>0).sum(axis=1)
                if m in ('public','clean','file_safe','q5'):
                    rec[m+'_date']=dated[:,0,k]
                    rec[m+'_cal5']=dated[:,:,k].sum(axis=1)
                    rec[m+'_cal_min']=dated[:,:,k].min(axis=1)
                    rec[m+'_work_min']=grid[d[i[:,None]-np.arange(5)]-first,k].min(axis=1)
        kept.append(pd.DataFrame(rec))
    b=a.merge(pd.concat(kept,ignore_index=True),on=['ticker','T'],validate='one_to_one')
    assert len(a)==len(b) and (b.news_count==b.public_total).all() and (b.last_day_count==b.public_T).all()
    assert (b.covered_days==b.public_days).all() and ((b.r>0)==b.y).all()
    assert (b['T']<b.D).all()
    b.to_parquet(C/(ds+'.parquet'),compression='zstd',index=False)
    print(ds,len(b),meta,flush=True)
    return meta
if __name__=='__main__':
    info={}
    for ds in DATA:info[ds]=pack(ds)
    (HERE/'input_check.json').write_text(json.dumps(info,indent=2))
