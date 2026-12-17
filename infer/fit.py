"""Exploratory reconstruction from TRAIN counts, never export row selections."""
from features import *
import hashlib, itertools
def train_targets():
    import csv
    with (BASE/'targets.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='train']
    return {r['dataset']:(int(r['paper_up']),int(r['paper_down'])) for r in rows}
def cols(frame):
    return ['all']+[c for c in frame.columns if c.startswith(('public_','file_safe_','clean_','q'))]
def cuts(d):
    r=d.r.to_numpy()
    sn=(r<-.005)|(r>=.0055)
    yield 'none',np.ones(len(d),dtype=bool)
    yield 'stocknet',sn
    for bp in [25,50,75,100,150,200,250,300,400,500]:
        yield 'abs'+str(bp),np.abs(r)>=bp/10000
    yield 'all5prior_and_sn',sn & d.prev_pass.eq(5).to_numpy()
def bound(v,n):
    # Return interval (lo,hi] that preserves exactly n values at |r| >= threshold.
    # 0 is assigned to the non-up group. Never split equal observations.
    if len(v)<n or n<1:return None
    if len(v)==n:return (-1.,float(np.min(v)))
    a=np.partition(v,[len(v)-n-1,len(v)-n])
    lo,hi=a[len(v)-n-1],a[len(v)-n]
    return (float(lo),float(hi)) if lo<hi else None
def counts(x,y,mask):
    k=int(x.max())+1
    return [np.bincount(x[mask & (y==v)],minlength=k)[::-1].cumsum()[::-1] for v in [1,0]]
def grid(d,target,ds):
    y=d.y.to_numpy()
    out=[]
    cts=list(cuts(d))
    for col in cols(d):
        x=np.ones(len(d),dtype=np.int32) if col=='all' else d[col].to_numpy(dtype=np.int32)
        source=col.split('_')[0]
        for movement,mask in cts:
            pos,neg=counts(x,y,mask)
            for k in range(1,len(pos)):
                if pos[k]+neg[k]==0:break
                # Keep every integer k with at least one match, including skipped integer counts.
                u,v=int(pos[k]),int(neg[k])
                du,dv=u-target[0],v-target[1]
                out.append((ds,col,movement,k,u,v,u+v,abs(du)+abs(dv),abs(du+dv),abs(du-dv)))
    df=pd.DataFrame(out,columns='dataset feature movement k up down n delta_class delta_n delta_skew'.split())
    return df
def candidates(df):
    # Sorted stably. If counts tie, prefer earlier-listed specifications.
    return df.sort_values(['delta_class','delta_n'],kind='stable').iloc[0]
def train():
    t=train_targets()
    grids=[]; fixed=[]; inverse=[]
    for ds in DATA:
        d=pd.read_parquet(C/(ds+'.parquet'),filters=[('split','==','train')])
        assert set(d.split)=={'train'}
        g=grid(d,t[ds],ds)
        grids.append(g)
        public=g.feature.str.startswith(('public_','all'))
        m0=g.movement=='none'
        families={'common_public':public,'public_counts_only':public&m0,'public_stocknet':public&(g.movement=='stocknet'),
             'public_price_only':g.feature=='all','all_sources':np.ones(len(g),dtype=bool)}
        if ds!=DATA[0]:
            families['qwen5']=g.feature.str.startswith('q5_')&m0
            families['proxy_no_price']=g.feature.str.startswith('q')&m0
        for family,m in families.items():
            b=candidates(g[m]).to_dict();b['family']=family;fixed.append(b)
        for feat in ['all','public_total','public_min','public_work_min','public_cal_min','public_T','public_date']+([] if ds==DATA[0] else ['q5_total','q5_min']):
            z=d if feat=='all' else d[d[feat]>=1]
            p=bound(z.r[z.y==1].to_numpy(),t[ds][0])
            n=bound(-z.r[z.y==0].to_numpy(),t[ds][1])
            if p and n:
                inverse.append(dict(dataset=ds,feature=feat,up_lo=p[0],up_hi=p[1],down_lo=n[0],down_hi=n[1],
                        pos_cut=max(0,sum(p)/2),neg_cut=max(0,sum(n)/2)))
    grid_all=pd.concat(grids,ignore_index=True)
    # Identical rule, not three market-dependent values of k. Equal weight per market.
    shared=grid_all[grid_all.feature.str.startswith(('public_','all'))].copy()
    shared['loss']=shared.delta_class/shared.dataset.map({s:sum(t[s]) for s in DATA})
    ranks=shared.groupby(['feature','movement','k'],sort=False).loss.agg(['mean','count'])
    ranks=ranks[ranks['count']==len(DATA)].sort_values('mean',kind='stable')
    b=ranks.index[0]
    for _,v in shared[(shared.feature==b[0])&(shared.movement==b[1])&(shared.k==b[2])].iterrows():
        rec=v.drop(index=['loss']).to_dict();rec['family']='one_rule';fixed.append(rec)
    ranks.head(40).to_csv(HERE/'shared_train_top.csv')
    pd.DataFrame(fixed).to_csv(HERE/'frozen_rules.csv',index=False)
    pd.DataFrame(inverse).to_csv(HERE/'frozen_price_intervals.csv',index=False)
    grid_all.to_csv(HERE/'train_grid.csv.gz',compression={'method':'gzip','mtime':0},index=False)
    digest={fn:hashlib.sha256((HERE/fn).read_bytes()).hexdigest() for fn in ['frozen_rules.csv','frozen_price_intervals.csv','train_grid.csv.gz']}
    (HERE/'freeze_sha256.json').write_text(json.dumps(digest,indent=2))
    print(grid_all.groupby('dataset').agg(rules=('k','size'),best=('delta_class','min'),exact=('delta_class',lambda x:int(x.eq(0).sum()))))
    print(pd.DataFrame(fixed)[['dataset','family','feature','movement','k','n','up','down','delta_class']].to_string(index=False))
if __name__=='__main__':train()
