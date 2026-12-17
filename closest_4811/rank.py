"""Compare the existing 4,811 exact-training families without modifying source data."""
from pathlib import Path
import os, json, itertools, hashlib
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent
PRIOR=Path(os.environ.get('PREVIOUS',OUT.parent/'raw_inference'))
CACHE=Path(os.environ.get('RAW',OUT.parent/'split_rules/cache'))
targets=pd.read_csv(PRIOR/'targets.csv').set_index(['dataset','split'])
def load(ds,tier,axis):
    b=pd.read_parquet(CACHE/f'{ds}_{tier}_base.parquet')
    name='phase_T' if axis=='T' else 'phase_D'
    f=b[(b.validSN if axis=='SN' else b.valid5)&b[name].between(0,2)].copy()
    f['part']=f[name]
    assert f.y.eq(f.r.gt(0).astype(int)).all()
    return f
def goal(ds,split):
    return tuple(int(targets.loc[(ds,split),m]) for m in ['paper_up','paper_down'])
def counts(x,t):
    return len(x)-int(np.searchsorted(x,t,side='left'))
def feasible(v,n):
    if len(v)<n:return None
    if len(v)==n:return -1.,float(v.min())
    j=len(v)-n
    a=np.partition(v,[j-1,j])
    return (float(a[j-1]),float(a[j])) if a[j-1]<a[j] else None
def interior(l,h):
    mid=max(0,(l+h)/2)
    return mid if l<mid<=h else h
def options(l,h,dev,test):
    # Intersect the training interval (l,h] with every attainable dev/test count interval.
    # Use the original train midpoint whenever its held-out counts are the same.
    def interior_breaks(arr):
        return arr[np.searchsorted(arr,l,side='right'):np.searchsorted(arr,h,side='left')]
    edges=[l,*np.unique(np.r_[interior_breaks(dev),interior_breaks(test)]),h]
    mid=interior(l,h); opts=[]
    for a,b in zip(edges,edges[1:]):
        t=mid if a<mid<=b else interior(a,b)
        opts.append((t,counts(dev,t),counts(test,t),t==mid))
    return opts
def errors(u,d,t):
    return abs(u-t[0])+abs(d-t[1]),abs(u+d-sum(t))
def run():
    base=pd.read_csv(PRIOR/'threshold_check.csv')
    base=base[base['view']=='literal']
    assert int(base.train.sum())==4811
    res=[];tests=[]
    for (ds,tier,axis),q in base.groupby(['dataset','tier','axis'],sort=False):
        df=load(ds,tier,axis)
        r=np.abs(df.r.values)
        sign=df.y.values
        phase=df.part.values
        target=[goal(ds,s) for s in ['train','dev','test']]
        masks=[[(phase==p)&(sign==s) for p in range(3)] for s in (1,0)]
        for row in q.itertuples():
            f=row.feature
            x=df[f].to_numpy() if f!='any' else np.ones(len(df),dtype=np.int32)
            pieces=[[(x[m],r[m]) for m in mm] for mm in masks]
            nvalid=0
            for k in range(1,row.capacity+1):
                bounds=[feasible(a[u>=k],want) for ((u,a),_,_),want in zip(pieces,target[0])]
                if not all(bounds):continue
                nvalid+=1
                ident=f'{ds}/{tier}/{axis}/{f}/{k}'
                up,down=[options(*limits,np.sort(b[v>=k]),np.sort(c[w>=k])) for limits,(_,(v,b),(w,c)) in zip(bounds,pieces)]
                for pu,pdwn in itertools.product(up,down):
                    a,du,tu,ma=pu
                    b,dd,td,mb=pdwn
                    de,dn=errors(du,dd,target[1]);te,tn=errors(tu,td,target[2])
                    res.append((ds,tier,axis,f,k,ident,*bounds[0],*bounds[1],a,b,ma and mb,
                        du,dd,du+dd,tu,td,tu+td,de,te,dn,tn,de+te,dn+tn,max(de,te)))
            assert nvalid==row.train,(row,nvalid)
            tests.append(nvalid)
        print(ds,tier,axis,'complete',flush=True)
    cols='dataset tier axis feature k rule_id up_lo up_hi down_lo down_hi up_cut down_cut midpoint dev_up dev_down dev_n test_up test_down test_n dev_error test_error dev_size_error test_size_error joint_error joint_size_error worst_split'.split()
    a=pd.DataFrame(res,columns=cols)
    assert len(a[a.midpoint])==a.rule_id.nunique()==sum(tests)==4811
    assert a[a.midpoint].rule_id.is_unique
    print('attainable aggregate combinations',len(a))
    a.to_csv(OUT/'attainable.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    priorities={
      'joint':['joint_error','joint_size_error','worst_split'],
      'train_midpoint':['joint_error','joint_size_error','worst_split'],
      'dev_only':['dev_error','dev_size_error'],
      'test_only':['test_error','test_size_error'],
      'size_only':['joint_size_error','joint_error','worst_split']}
    winners=[];ties=[]; selects=[]
    for obj,keys in priorities.items():
        g=a[a.midpoint].copy() if obj=='train_midpoint' else a.copy()
        g['adjusted']=(~g.midpoint).astype(int)
        g=g.sort_values(keys+['adjusted','rule_id','up_cut','down_cut'],kind='stable').drop_duplicates('rule_id')
        g['objective']=obj
        g['rank']=g.groupby('dataset').cumcount()+1
        if obj=='joint':
            g.to_csv(OUT/'ranked_4811.csv',index=False)
            q=g.groupby(['dataset','tier'],sort=False).head(1)
            q.to_csv(OUT/'best_by_source.csv',index=False)
        if obj=='train_midpoint':g.to_csv(OUT/'midpoint_4811.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        for ds,p in g.groupby('dataset',sort=False):
            winner=p.iloc[0].to_dict()
            winners.append(winner)
            tied=p[p[keys[0]]==winner[keys[0]]]
            ties.append(tied)
            print(obj,ds,'ties',len(tied),winner['rule_id'],winner['up_cut'],winner['down_cut'],[winner[z] for z in 'dev_up dev_down test_up test_down joint_error'.split()],flush=True)
    w=pd.DataFrame(winners)
    w.to_csv(OUT/'winners.csv',index=False)
    pd.concat(ties).to_csv(OUT/'ties.csv',index=False)
    for obj in priorities:
        for ds in ['AgentPEN-US','CMIN-US','CMIN-CN']:
            z=w[(w.objective==obj)&(w.dataset==ds)].iloc[0]
            for phase in ['train','dev','test']:
                pu,pdwn=goal(ds,phase)
                u,d=(pu,pdwn) if phase=='train' else (int(z[phase+'_up']),int(z[phase+'_down']))
                p=pu+pdwn;n=u+d
                selects.append(dict(objective=obj,dataset=ds,phase=phase,rule_id=z.rule_id,up_cut=z.up_cut,down_cut=z.down_cut,
                    n=n,paper_n=p,diff_n=n-p,up=u,paper_up=pu,diff_up=u-pu,down=d,paper_down=pdwn,diff_down=d-pdwn,
                    up_pct=100*u/n if n else np.nan,paper_up_pct=100*pu/p,diff_pp=100*(u/n-pu/p) if n else np.nan,
                    error=abs(u-pu)+abs(d-pdwn)))
    comp=pd.DataFrame(selects)
    comp.to_csv(OUT/'comparisons.csv',index=False)
    comp[comp.objective=='joint'].to_csv(OUT/'joint.csv',index=False)
    print(comp[(comp.objective=='joint')&(comp.phase!='train')][['dataset','phase','n','diff_n','up','diff_up','down','diff_down','up_pct','paper_up_pct','diff_pp']].round(3).to_string(index=False))
if __name__=='__main__':run()
