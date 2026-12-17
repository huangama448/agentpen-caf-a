"""Necessary condition for any fixed ticker subset. Certificates use integer arithmetic."""
from features import *
from scipy.optimize import linprog
def check_stocksets():
    goals=pd.read_csv(BASE/'targets.csv').set_index(['dataset','split'])
    rows=[]
    for ds in DATA:
        d=pd.read_parquet(C/(ds+'.parquet'))
        sn=(d.r<-.005)|(d.r>=.0055)
        goal=np.array([int(goals.loc[(ds,s),field]) for s in PH for field in ['paper_up','paper_down']],dtype='int64')
        sets={'all':d,'nonempty':d[d.public_total>0],'daily':d[d.public_min>0],
            'price':d[sn],'price_nonempty':d[sn&(d.public_total>0)],'price_daily':d[sn&(d.public_min>0)],
            'stocknet_D':pd.read_parquet(BASE/ds/'stocknet_candidate.parquet')}
        for name,a in sets.items():
            arr=a.groupby(['split','y','ticker']).size().unstack(fill_value=0)
            mat=arr.reindex([(s,j) for s in PH for j in [1,0]]).to_numpy(dtype='int64')
            # For all 0<=x<=1, c'*mat*x <= sum_i max((c'*mat)_i,0).
            # Find a direction c separating goal from all such possibilities.
            n=mat.shape[1]
            res=linprog(np.r_[-goal,np.ones(n)],A_ub=np.hstack([mat.T,-np.eye(n)]),
                        b_ub=np.zeros(n),bounds=[(-1,1)]*6+[(0,None)]*n,method='highs')
            assert res.success
            cert=np.rint(res.x[:6]*1_000_000).astype('int64')
            upper=int(np.maximum(0,cert@mat).sum())
            rhs=int(cert@goal)
            rows.append(dict(dataset=ds,rule=name,impossible_by_bound=rhs>upper,
                certificate=' '.join(map(str,cert)),actual_max=upper,target=rhs))
    f=pd.DataFrame(rows)
    f.to_csv(HERE/'ticker_subsets.csv',index=False)
    print(f.pivot(index='rule',columns='dataset',values='impossible_by_bound').to_string())
if __name__=='__main__':check_stocksets()
