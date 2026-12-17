from fit import *
from bisect import bisect_right
def check():
    rng=np.random.default_rng(938)
    for it in range(300):
        n=int(rng.integers(1,400))
        v=np.sort(rng.integers(0,50,size=n))[::-1].astype(float)
        x=rng.integers(0,20,size=n)
        num=int(rng.integers(1,n+1))
        lo,hi=sweep(x,v,num)
        for k in range(1,max(x)+2):
            candidates=v[x>=k]
            assert (len(candidates)>=num)==(k<=len(lo))
            if k<=len(lo):
                assert hi[k-1]==candidates[num-1]
                assert lo[k-1]==(candidates[num] if len(candidates)>num else -1)
    qc={'random_tie_tests':300,'windows_checked':{},'verified_cutoffs':0}
    ref=pd.read_csv(HERE/'price_fit.csv',float_precision='round_trip')
    for ds,tier in COHORTS:
        data=read(ds+'_'+tier+'_base')
        p=read(ds+'_'+tier+'_price')
        h=read(ds+'_news')
        news={(r.ticker,int(np.datetime64(r.date,'D').astype(int))):getattr(r,tier) for r in h.itertuples() if getattr(r,tier)}
        cal={s:utc(g.date).tolist() for s,g in p.groupby('ticker')}
        subset=data[data.valid5 & data.validSN].sample(n=750,random_state=20261215)
        for z in subset.itertuples():
            ts=cal[z.ticker]; k=bisect_right(ts,z.T)
            assert ts[k]==z.D
            def get(j):return news.get((z.ticker,j),0)
            dates=ts[k-5:k]
            prev=ts[k-6] if k>=6 else dates[0]-1
            vals=[sum(get(t) for t in range(lo+1,hi+1)) for lo,hi in zip([prev]+dates,dates)]
            assert (sum(vals),vals[-1],min(vals),min(get(q) for q in dates))==(z.sess_total,z.sess_T,z.sess_min,z.work_min)
            bins=ts[bisect_right(ts,z.D-5):k+1]
            numbers=[0]*len(bins)
            for day in range(z.D-5,z.D):numbers[bisect_right(bins,day)]+=get(day)
            assert min(numbers)==z.sn_min and sum(min(m,30) for m in numbers)==z.sn_total_cap
        qc['windows_checked'][ds+'_'+tier]=len(subset)
        for axis,a,ph,fields in axes(data):
            tr=a[ph==0]
            for b in ref[(ref.dataset==ds)&(ref.tier==tier)&(ref['view']=='literal')&(ref.axis==axis)].itertuples():
                u=tr.r.values[feature(tr,b.feature)>=1]
                for arr,n,low,high in zip((u[u>0],-u[u<=0]),goal('train')[ds],(b.pos_lo,b.neg_lo),(b.pos_hi,b.neg_hi)):
                    r=np.sort(arr)[::-1]
                    assert (low,high)==(r[n] if len(r)>n else -1,r[n-1])
                    qc['verified_cutoffs']+=1
        if ds==AP:
            hist=HERE.parent/'AgentPEN_StockNet/public_sample_keys.csv'
            if hist.exists():
                old=pd.read_csv(hist)
                old=old[old.price_filter.eq(1)&old.ap_full.eq(1)]
                sel=data[data.sn_pass&(data.phase_D>=0)&(data.phase_D<3)&((data.r<-.005)|(data.r>=.0055))]
                keys={(r.ticker+'|'+np.datetime_as_string(np.datetime64(int(r.D),'D')),PH[r.phase_D],r.y) for r in sel.itertuples()}
                assert keys==set(zip(old.sid,old.split,old.up))
                qc['ap_overlap_with_previous_loader']=len(keys)
    tests=pd.read_csv(HERE/'threshold_check.csv')
    assert (tests.train>=tests.train_dev).all() and (tests.train_dev>=tests.all_three).all()
    assert (tests.all_three.sum()==len(json.loads((HERE/'exact_solutions.json').read_text())))
    qc['verified']=True
    write(qc,'validation')
    print(qc,flush=True)
if __name__=='__main__':check()
