"""Evaluate previously frozen rules and report compatibility of continuous cutoffs."""
from fit import *
def metrics(ds,key,mk,part,y,t,desc):
    out=[]
    for j,s in enumerate(PH):
        idx=mk&(part==j)
        u=int(y[idx].sum());n=int(idx.sum());v=n-u
        pu,pv=t[j]
        out.append(dict(dataset=ds,family=key,rule=desc,split=s,n=n,up=u,down=v,paper_n=pu+pv,
            paper_up=pu,paper_down=pv,delta_n=n-pu-pv,delta_up=u-pu,delta_down=v-pv,
            delta_class=abs(u-pu)+abs(v-pv),share=round(u/max(n,1),6),paper_share=round(pu/(pu+pv),6)))
    return out
def evaluate():
    checks=json.loads((HERE/'freeze_sha256.json').read_text())
    for fn,dg in checks.items():
        assert hashlib.sha256((HERE/fn).read_bytes()).hexdigest()==dg
    g=pd.read_csv(HERE/'frozen_rules.csv')
    inv=pd.read_csv(HERE/'frozen_price_intervals.csv',float_precision='round_trip')
    targets=pd.read_csv(BASE/'targets.csv').set_index(['dataset','split'])
    out=[]; counts=[]; intervals=[]; overview=[]
    for ds in DATA:
        d=pd.read_parquet(C/(ds+'.parquet'))
        t=[tuple(map(int,targets.loc[(ds,s),['paper_up','paper_down']])) for s in PH]
        y=d.y.to_numpy()
        part=pd.Categorical(d.split,categories=PH).codes
        r=d.r.to_numpy()
        masks=dict(cuts(d))
        for row in g[g.dataset==ds].itertuples():
            x=d[row.feature].to_numpy() if row.feature!='all' else np.ones(len(d),dtype=int)
            cond=(x>=row.k)&masks[row.movement]
            results=metrics(ds,row.family,cond,part,y,t,f'{row.feature}>={row.k} with {row.movement}')
            assert (results[0]['up'],results[0]['down'])==(row.up,row.down)
            out.extend(results)
        for row in inv[inv.dataset==ds].itertuples():
            cond=(r>=row.pos_cut)|(r<=-row.neg_cut)
            if row.feature!='all':cond&=d[row.feature].to_numpy()>=1
            res=metrics(ds,'inverse',cond,part,y,t,row.feature)
            assert res[0]['delta_class']==0
            out.extend(res)
        for col in ['public_total','public_min','public_days','public_T']+([] if ds==DATA[0] else ['q5_total','q5_min','q5_days','q5_T']):
            for k in ([1,10] if col.endswith('total') else [1]):
                mk=d[col].to_numpy()>=k
                out.extend(metrics(ds,'reference',mk,part,y,t,f'{col}>={k}'))
        sg=pd.read_parquet(BASE/ds/'stocknet_audit.parquet')
        sp=pd.Categorical(sg.split,categories=PH).codes
        out.extend(metrics(ds,'stocknet',sg.price_ok.to_numpy()&sg.coverage_ok.to_numpy(),sp,sg.y.to_numpy(),t,'public code'))
        # A separate impossibility check. For any k and stock-day text count x, can any
        # fixed pair of positive and negative tail thresholds reproduce all six counts?
        for name in cols(d)+['sn_bins','sn_count','sn_coverage']:
            if name.startswith('sn_'):
                xs={'sn_bins':sg.covered_days,'sn_count':sg.news_count,'sn_coverage':sg.coverage_ok}[name].astype('int32').to_numpy()
                returns=sg.movement.to_numpy();ph=sp
                cat='stocknet_D'
            else:
                xs=np.ones(len(d),dtype=np.int32) if name=='all' else d[name].to_numpy()
                returns=r;ph=part
                cat='agentpen_T'
            blocks=[]
            for j,phase in enumerate(PH):
                for idx,side in enumerate(['up','down']):
                    want=t[j][idx]
                    mask=(ph==j)&((returns>0) if idx==0 else (returns<=0))
                    v=np.abs(returns[mask]);x=xs[mask]
                    blocks.append((x,v,want))
            # All integer minima beyond 'maxk' fail by count alone.
            capacities=[int(np.partition(x,-want)[-want]) if len(x)>=want else 0 for x,v,want in blocks]
            train_max=min(capacities[:2])
            td_max=min(capacities[:4])
            maxk=min(capacities)
            compatible=0;train_and_dev=0;train_possible=0
            for k in range(1,train_max+1):
                bd=[bound(v[x>=k],want) for x,v,want in blocks]
                if all(bd[:2]):train_possible+=1
                if k==1:
                    for ii,z in enumerate(bd):
                        if z is None:continue
                        intervals.append(dict(dataset=ds,axis=cat,feature=name,k=1,split=PH[ii//2],side=['up','down'][ii%2],lo_pct=z[0]*100,hi_pct=z[1]*100))
                def overlap(q):
                    if not all(q):return False
                    return all(max(z[0] for z in q[u::2]) < min(z[1] for z in q[u::2]) for u in range(2))
                if overlap(bd[:4]):train_and_dev+=1
                if overlap(bd):compatible+=1
            counts.append(dict(dataset=ds,axis=cat,feature=name,max_train_k=train_max,max_train_dev_k=td_max,max_k_by_capacity=maxk,train_possible=train_possible,train_dev=train_and_dev,all_splits=compatible))
        # No minimum text count, with or without exact shared price thresholds across all splits.
        overview.append((ds,len(d),int((d.public_total>0).sum())))
        print(ds,'done',flush=True)
    scores=pd.DataFrame(out)
    scores.to_csv(HERE/'scores.csv',index=False)
    pd.DataFrame(intervals).to_csv(HERE/'implied_cutoffs.csv',index=False)
    c=pd.DataFrame(counts)
    c.to_csv(HERE/'continuous_check.csv',index=False)
    print(c.groupby('dataset').sum(numeric_only=True))
    print(scores[(scores.family=='common_public')|((scores.family=='inverse')&(scores.rule=='all'))][['dataset','family','rule','split','n','up','down','paper_n','delta_class']].to_string(index=False))
if __name__=='__main__':evaluate()
