"""Check saved scores and every continuous-interval result via a separate order statistic implementation."""
from features import *
from math import comb,log10
def validate():
    summary={}
    score=pd.read_csv(HERE/'scores.csv')
    grid=pd.read_csv(HERE/'train_grid.csv.gz')
    inv=pd.read_csv(HERE/'frozen_price_intervals.csv',float_precision='round_trip')
    rules=pd.read_csv(HERE/'frozen_rules.csv')
    checks=pd.read_csv(HERE/'continuous_check.csv')
    goalframe=pd.read_csv(BASE/'targets.csv').set_index(['dataset','split'])
    assert len(grid[grid.delta_class==0])==0
    for ds in DATA:
        a=pd.read_parquet(C/(ds+'.parquet'))
        sn=pd.read_parquet(BASE/ds/'stocknet_audit.parquet')
        assert (a.public_total==a.news_count).all() and ((a.r>0)==a.y).all()
        targets=np.array([[goalframe.loc[(ds,s),'paper_'+f] for f in ['up','down']] for s in PH])
        for rr in rules[rules.dataset==ds].itertuples():
            m=np.ones(len(a),dtype=bool) if rr.feature=='all' else a[rr.feature].ge(rr.k)
            if rr.movement=='stocknet':m=m&(~a.r.between(-.005,.0055,inclusive='left'))
            elif rr.movement.startswith('abs'):m=m&(a.r.abs()>=int(rr.movement[3:])/10000)
            else:assert rr.movement=='none'
            q=score[(score.dataset==ds)&(score.family==rr.family)]
            for r in q.itertuples():
                v=a[m&(a.split==r.split)]
                assert len(v)==r.n and v.y.sum()==r.up
        for row in inv[inv.dataset==ds].itertuples():
            r=a if row.feature=='all' else a[a[row.feature]>0]
            q=score[(score.dataset==ds)&(score.family=='inverse')&(score.rule==row.feature)]
            for v in q.itertuples():
                w=r[r.split==v.split]
                assert (w.r>=row.pos_cut).sum()==v.up and (w.r<=-row.neg_cut).sum()==v.down
        z=checks[checks.dataset==ds]
        for v in z.itertuples():
            if v.axis=='stocknet_D':
                b=sn;returns=b.movement.to_numpy()
                x=b[{'sn_bins':'covered_days','sn_count':'news_count','sn_coverage':'coverage_ok'}[v.feature]].to_numpy(dtype=int)
            else:
                b=a;returns=b.r.to_numpy()
                x=np.ones(len(a),dtype=int) if v.feature=='all' else b[v.feature].to_numpy()
            pieces=[]
            for i,s in enumerate(PH):
                phase=(b.split==s).to_numpy()
                for j in (0,1):
                    mask=phase&((returns>0) if j==0 else (returns<=0))
                    vals=np.abs(returns[mask])
                    order=np.argsort(-vals)
                    pieces.append((vals[order],x[mask][order],targets[i,j]))
            expected=0;td=0;all_ok=0
            for k in range(1,v.max_train_k+2):
                lo=[-2.,-2.];hi=[np.inf,np.inf]
                for ii,(r,xx,want) in enumerate(pieces):
                    idx=np.flatnonzero(xx>=k)
                    if len(idx)<want:
                        assert ii>=2 or k>v.max_train_k
                        break
                    assert ii<1 or k<=v.max_train_k
                    j=ii%2
                    hi[j]=min(hi[j],r[idx[want-1]])
                    lo[j]=max(lo[j],r[idx[want]] if len(idx)>want else -1.)
                    if lo[j]>=hi[j]:break
                    if ii==1:expected+=1
                    if ii==3:td+=1
                    if ii==5:all_ok+=1
            assert (expected,td,all_ok)==(v.train_possible,v.train_dev,v.all_splits)
        test=a[(a.split=='test')&(a.news_count>0)]
        up=int(test.y.sum());down=len(test)-up
        total=log10(comb(up,int(targets[2,0])))+log10(comb(down,int(targets[2,1])))
        summary[ds]=dict(train_grid=int((grid.dataset==ds).sum()),continuous=int(z.max_train_k.sum()),
             possible_train=int(z.train_possible.sum()),possible_train_dev=int(z.train_dev.sum()),
             possible_all=int(z.all_splits.sum()),eligible_up=up,eligible_other=down,
             log10_possible_test_subsets=total)
        print(ds,summary[ds],flush=True)
    (HERE/'validation.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':validate()
