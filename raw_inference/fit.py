"""No rule selection from dev/test. The search uses only training counts and no model output."""
from windows import *
from numba import njit
@njit
def sweep(x,r,n):
    """Input sorted by decreasing |r|. For every integer k find (n+1)st and nth among x>=k."""
    top=int(x.max())
    hist=np.zeros(top+1,np.int64)
    p=0;j=0;count=0;upper=np.zeros(top);lower=np.full(top,-1.)
    for k in range(1,top+1):
        count-=hist[k-1]
        while count<n and p<len(x):
            if x[p]>=k:
                hist[x[p]]+=1
                count+=1
            p+=1
        if count<n:return lower[:k-1],upper[:k-1]
        upper[k-1]=r[p-1]
        j=max(p,j)
        while j<len(x) and x[j]<k:j+=1
        if j<len(x):lower[k-1]=r[j]
    return lower,upper
def goal(s):
    with (HERE/'targets.csv').open() as f:
        return {q['dataset']:(int(q['paper_up']),int(q['paper_down'])) for q in csv.DictReader(f) if q['split']==s}
def order(a):
    r=a.r.values
    pos=np.argsort(-r)
    npos=int((r>0).sum())
    return [(pos[:npos],r[pos[:npos]]),(pos[npos:][::-1],-r[pos[npos:][::-1]])]
def feature(a,col):
    return a[col].values if col!='any' else np.ones(len(a),dtype='int64')
def bands(x,orders,t):
    z=[sweep(x[idx].astype('int64'),v,want) if len(idx) else (np.array([]),np.array([])) for (idx,v),want in zip(orders,t)]
    m=min(len(q[0]) for q in z)
    return np.array([[q[0][:m],q[1][:m]] for q in z])
def forms(a,axis):
    r=a.r.values
    yield 'none',np.ones(len(r),dtype=bool)
    yield 'stocknet',(r<-.005)|(r>=.0055)
    for x in (25,50,75,100,150,200,250,300,400,500):
        yield f'abs{x}',np.abs(r)>=x/10000
    if axis!='SN':yield 'sn_history',(a.past_ok.values==5)&((r<-.005)|(r>=.0055))
def fit():
    targets=goal('train')
    best=[]; summary=[]; inverse=[]
    for ds,tier in COHORTS:
        u0,d0=targets[ds]
        for view,df in views(ds,tier):
            for axis,ad,phase,fields in axes(df):
                a=ad[phase==0]
                y=a.y.values.astype(bool)
                hdr=dict(dataset=ds,tier=tier,view=view,axis=axis)
                rank=order(a)
                selections={};tested=0;exact=0
                flags=list(forms(a,axis))
                for col in fields:
                    x=feature(a,col)
                    bounds=bands(x,rank,(u0,d0))
                    if bounds.shape[-1] and (bounds[:,1,0]>bounds[:,0,0]).all():
                        vals=bounds[:,:,0]
                        inverse.append(dict(**hdr,feature=col,pos_lo=vals[0,0],pos_hi=vals[0,1],neg_lo=vals[1,0],neg_hi=vals[1,1],
                          pos=max(0,vals[0].mean()),neg=max(0,vals[1].mean())))
                    for name,ok in flags:
                        b=int(x.max())
                        if b<1:continue
                        u,v=[np.bincount(x[ok&mask],minlength=b+1)[::-1].cumsum()[::-1][1:] for mask in (y,~y)]
                        valid=(u+v)>0
                        if not valid.any():continue
                        err=np.abs(u-u0)+np.abs(v-d0)
                        ndiff=np.abs(u+v-u0-d0)
                        tested+=int(valid.sum());exact+=int((err==0).sum())
                        idx=np.flatnonzero(valid)[np.lexsort((ndiff[valid],err[valid]))[0]]
                        families=['closest']+(['news_only'] if name=='none' else [])+(['with_stocknet'] if name=='stocknet' else [])
                        for group in families:
                            loss=(int(err[idx]),int(ndiff[idx]))
                            if group not in selections or loss<selections[group][0]:
                                selections[group]=(loss,dict(**hdr,family=group,feature=col,minimum=int(idx)+1,price=name,
                                      train_up=int(u[idx]),train_down=int(v[idx]),train_error=loss[0]))
                best.extend(v[1] for v in selections.values())
                summary.append(dict(**hdr,combinations=tested,train_exact=exact))
        print(ds,tier,'fitted',flush=True)
    dg={}
    for fname,items in [('frozen.csv',best),('price_fit.csv',inverse),('grid_summary.csv',summary)]:
        pd.DataFrame(items).to_csv(HERE/fname,index=False)
        dg[fname]=hashlib.sha256((HERE/fname).read_bytes()).hexdigest()
    write(dg,'frozen_hashes')
if __name__=='__main__':fit()
