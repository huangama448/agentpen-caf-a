"""Test fixed train-only decisions. Separately ask if any constant tail thresholds can work."""
from fit import *
def score(header,mask,ph,y,t,answer):
    for j,s in enumerate(PH):
        m=mask&(ph==j)
        u=int(y[m].sum());v=int(m.sum())-u
        up,dn=t[j]
        answer.append(dict(**header,split=s,n=u+v,up=u,down=v,paper_n=up+dn,paper_up=up,paper_down=dn,
            delta_n=u+v-up-dn,l1=abs(u-up)+abs(v-dn),exact=(u,v)==(up,dn)))
def run():
    for name,h in json.loads((HERE/'frozen_hashes.json').read_text()).items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h
    fit=pd.read_csv(HERE/'frozen.csv',keep_default_na=False)
    pri=pd.read_csv(HERE/'price_fit.csv',keep_default_na=False,float_precision='round_trip')
    results=[];counter=[];winners=[];selected=[]
    for ds,tier in COHORTS:
        t=[goal(s)[ds] for s in PH]
        for view,df in views(ds,tier,include_optional=True):
            primary=not view.startswith('hyp') or view=='hyp00'
            for axis,a,ph,fields in axes(df):
                hdr=dict(dataset=ds,tier=tier,view=view,axis=axis)
                y=a.y.values
                r=a.r.values
                prices=dict(forms(a,axis))
                if primary:
                    sub=fit[(fit.dataset==ds)&(fit.tier==tier)&(fit['view']==view)&(fit.axis==axis)]
                    assert len(sub)==3
                    for b in sub.itertuples():
                        cond=prices[b.price]&(feature(a,b.feature)>=b.minimum)
                        score(dict(**hdr,family=b.family,feature=b.feature,k=b.minimum,price=b.price),cond,ph,y,t,results)
                        assert results[-3]['up']==b.train_up and results[-3]['down']==b.train_down
                    for b in pri[(pri.dataset==ds)&(pri.tier==tier)&(pri['view']==view)&(pri.axis==axis)].itertuples():
                        cond=((r>=b.pos)|(r<=-b.neg))&(feature(a,b.feature)>=1)
                        score(dict(**hdr,family='reverse',feature=b.feature,k=1,price='derived'),cond,ph,y,t,results)
                        assert results[-3]['exact']
                # Observe published-threshold controls on every assumed stock crosswalk.
                ref=['any','sess_total','sess_min'] if axis!='SN' else ['any','sn_min']
                for f in ref:
                    for price in ['none','stocknet']:
                        score(dict(**hdr,family='standard',feature=f,k=1,price=price),prices[price]&(feature(a,f)>=1),ph,y,t,results)
                idx=[np.flatnonzero(ph==j) for j in range(3)]
                orders=[order(a.iloc[v]) for v in idx]
                for col in fields:
                    x=feature(a,col)
                    bs=[bands(x[ix],o,goal_num) for ix,o,goal_num in zip(idx,orders,t)]
                    caps=[];success=[]
                    for m in [1,2,3]:
                        width=min(b.shape[-1] for b in bs[:m])
                        caps.append(width)
                        h=np.stack([b[:,:,:width] for b in bs[:m]])
                        lo=h[:,:,0,:].max(axis=0);hi=h[:,:,1,:].min(axis=0)
                        feasible=(lo<hi).all(axis=0)
                        success.append(int(feasible.sum()))
                        if m==3 and feasible.any():
                            for k in np.flatnonzero(feasible):
                                winners.append(dict(**hdr,feature=col,k=int(k)+1,low=lo[:,k].tolist(),high=hi[:,k].tolist()))
                    counter.append(dict(**hdr,feature=col,capacity=caps[0],capacity_dev=caps[1],capacity_all=caps[2],
                          train=success[0],train_dev=success[1],all_three=success[2]))
        print(ds,tier,'checked',flush=True)
    scores=pd.DataFrame(results);tab=pd.DataFrame(counter)
    scores.to_csv(HERE/'scores.csv',index=False)
    tab.to_csv(HERE/'threshold_check.csv',index=False)
    write(winners,'exact_solutions')
    grouper=['dataset','tier','view']
    row=tab.groupby(grouper,sort=False)[['capacity','train','train_dev','all_three']].sum()
    row.to_csv(HERE/'by_variant.csv')
    print(row.loc[row.index.get_level_values('view')=='literal'].to_string())
    print('all variants',tab[['capacity','train','train_dev','all_three']].sum().to_dict())
    print('fully matched rules',len(winners))
    print('single splits',scores[scores.exact&(scores.family!='reverse')].shape)
    headline=scores[(scores['view']=='literal') & (((scores.axis=='T') & (scores.family=='closest')) |
        ((scores.axis=='SN') & (scores.family=='standard') & (scores.price=='stocknet') & (scores.feature=='sn_min')))]
    headline.to_csv(HERE/'main_comparison.csv',index=False)
    inverse=scores[(scores['view']=='literal')&(scores.axis=='SN')&(scores.family=='reverse')&(scores.feature=='sn_min')]
    inverse.to_csv(HERE/'inverse_comparison.csv',index=False)
    assert len(headline)==30 and len(inverse)==15
if __name__=='__main__':run()
