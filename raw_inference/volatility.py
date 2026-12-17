"""Extra compatibility check: require x>=k and next return / trailing volatility above fixed tails."""
from fit import *
def run():
    allchecks=[]
    for ds,tier in COHORTS:
        t=[goal(s)[ds] for s in PH]
        p=read(ds+'_'+tier+'_price').sort_values(['ticker','date'])
        p['D']=utc(p.date)
        for n in [20,60]:
            p[f'sigma{n}']=p.groupby('ticker').r.transform(lambda s:s.shift(1).rolling(n,min_periods=n).std())
        for view,data in views(ds,tier):
            if view.startswith('hyp') or view=='matched104':continue
            data=data.merge(p[['ticker','D','sigma20','sigma60']],on=['ticker','D'],validate='one_to_one')
            for n in (20,60):
                tmp=data[data[f'sigma{n}']>1e-12].copy()
                tmp['r']=tmp.r/tmp[f'sigma{n}']
                assert ((tmp.r>0)==tmp.y).all()
                for ax,a,ph,fields in axes(tmp):
                    ix=[np.flatnonzero(ph==j) for j in range(3)]
                    ranks=[order(a.iloc[j]) for j in ix]
                    for f in fields:
                        x=feature(a,f)
                        bd=[bands(x[ind],rank,want) for ind,rank,want in zip(ix,ranks,t)]
                        success=[]
                        for q in [1,2,3]:
                            length=min(v.shape[-1] for v in bd[:q])
                            mat=np.stack([v[:,:,:length] for v in bd[:q]])
                            feasible=(mat[:,:,0].max(axis=0)<mat[:,:,1].min(axis=0)).all(axis=0)
                            success.append(int(feasible.sum()))
                        allchecks.append(dict(dataset=ds,tier=tier,view=view,lookback=n,axis=ax,feature=f,
                                      capacity=bd[0].shape[-1],train=success[0],train_dev=success[1],all_three=success[2]))
        print(ds,tier,'done',flush=True)
    result=pd.DataFrame(allchecks)
    result.to_csv(HERE/'volatility_check.csv',index=False)
    print(result.groupby(['dataset','tier'])[['capacity','train','train_dev','all_three']].sum().to_string())
if __name__=='__main__':run()
