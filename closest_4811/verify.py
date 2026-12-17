from rank import *
from datetime import date,timedelta
from collections import Counter
from bisect import bisect_right
def save_keys(w):
    # Rebuild directly from original daily counts and quote series, without the feature cache.
    ds=w.dataset; tier=w.tier
    news=pd.read_parquet(CACHE/(ds+'_news.parquet'))
    quotes=pd.read_parquet(CACHE/(ds+'_'+tier+'_price.parquet'))
    qty=Counter({(row.ticker,date.fromisoformat(row.date).toordinal()):getattr(row,tier) for row in news.itertuples()})
    spec=targets.loc[ds]
    boundaries=[date.fromisoformat(x).toordinal() for x in list(spec.start)+[spec.end_exclusive.iloc[-1]]]
    rows=[]
    for ticker,g in quotes.groupby('ticker'):
        g=g.sort_values('date')
        dates=list(map(lambda t:date.fromisoformat(t).toordinal(),g.date))
        r=g.r.values
        if tier=='raw':
            rp=g.adj.values[1:]/g.adj.values[:-1]-1
            assert np.allclose(r[1:],rp,rtol=0,atol=1.e-15)
        for i in range(1,len(dates)):
            D,T=dates[i],dates[i-1]
            day=T if w.axis=='T' else D
            if not boundaries[0]<=day<boundaries[-1]:continue
            phase=['train','dev','test'][bisect_right(boundaries,day)-1]
            if not (r[i]>=w.up_cut or r[i]<=-w.down_cut):continue
            if w.axis=='SN':
                start=bisect_right(dates,D-5)
                if not start or not np.isfinite(r[start-1]):continue
                bins=dates[start:i+1]
                if w.feature=='sn_min':
                    ns=[0]*len(bins)
                    for j in range(D-5,D):ns[bisect_right(bins,j)]+=qty[ticker,j]
                    v=min(ns)
                elif w.feature=='sn_calendar_min':
                    v=min(qty[ticker,j] for j in range(D-5,D))
                else:raise ValueError(w.feature)
            else:
                assert w.axis=='T' and w.feature=='work_T'
                if i<5 or not np.isfinite(r[i-5]):continue
                v=qty[ticker,T]
            if v>=w.k:
                rows.append((ds,tier,ticker,date.fromordinal(T).isoformat(),date.fromordinal(D).isoformat(),phase,int(r[i]>0)))
    keys=pd.DataFrame(rows,columns=['dataset','tier','ticker','T','D','split','y'])
    assert not keys.duplicated(['dataset','ticker','D']).any()
    for j,s in enumerate(['train','dev','test']):
        sub=keys[keys.split==s]
        exp=goal(ds,s) if j==0 else (getattr(w,s+'_up'),getattr(w,s+'_down'))
        assert exp==(int(sub.y.sum()),int((1-sub.y).sum()))
    f=load(ds,tier,w.axis)
    f=f[(f[w.feature]>=w.k)&((f.r>=w.up_cut)|(f.r<=-w.down_cut))]
    assert set(zip(f.ticker,f.D))==set(zip(keys.ticker,keys.D.to_numpy(dtype='datetime64[D]').astype('int64')))
    keys.to_csv(OUT/(ds+'_diagnostic_keys.csv'),index=False)
    return len(keys)
def validate():
    ranks=pd.read_csv(OUT/'ranked_4811.csv',float_precision='round_trip')
    w=pd.read_csv(OUT/'winners.csv',float_precision='round_trip')
    opts=pd.read_csv(OUT/'attainable.csv.gz',float_precision='round_trip')
    res={}
    for ds,z in ranks.groupby('dataset'):
        res[ds]={'rules':len(z)}
        for split in ['dev','test']:
            u,d=goal(ds,split)
            assert ((z[split+'_up']-u).abs()+(z[split+'_down']-d).abs()==z[split+'_error']).all()
        assert z.joint_error.is_monotonic_increasing and z.rule_id.is_unique
        assert (z.joint_error==(z.dev_error+z.test_error)).all()
        assert opts[opts.dataset==ds].joint_error.min()==z.joint_error.iloc[0]
        for obj,metric in [('joint','joint_error'),('size_only','joint_size_error'),('dev_only','dev_error'),('test_only','test_error')]:
            a=w[(w.dataset==ds)&(w.objective==obj)].iloc[0]
            assert a[metric]==opts[opts.dataset==ds][metric].min()
    ds_ordered=['AgentPEN-US','CMIN-US','CMIN-CN']
    assert [res[d]['rules'] for d in ds_ordered]==[391,2482,1938]
    for row in w[w.objective=='joint'].itertuples():
        res[row.dataset]['rebuilt_keys']=save_keys(row)
        res[row.dataset]['identical_rule_at_midpoint']=bool(w[(w.dataset==row.dataset)&(w.objective=='train_midpoint')].iloc[0].rule_id==row.rule_id)
        print(row.dataset,res[row.dataset],flush=True)
    assert len(opts[opts.joint_error==0])==0
    # Verify all retained training counts and all validation/test predictions by direct masks.
    n=0
    for (ds,tier,axis),g in ranks.groupby(['dataset','tier','axis']):
        df=load(ds,tier,axis)
        r=df.r.to_numpy();ph=df.part.to_numpy()
        keys={k:df[k].values for k in g.feature.unique() if k!='any'}
        for row in g.itertuples():
            ok=True if row.feature=='any' else keys[row.feature]>=row.k
            y1=ok&(r>0)&(r>=row.up_cut)
            y0=ok&(r<=0)&(-r>=row.down_cut)
            assert np.bincount(ph[y1],minlength=3).tolist()==[goal(ds,'train')[0],row.dev_up,row.test_up]
            assert np.bincount(ph[y0],minlength=3).tolist()==[goal(ds,'train')[1],row.dev_down,row.test_down]
            n+=1
    assert n==4811
    res['checked_all']=n
    (OUT/'verification.json').write_text(json.dumps(res,indent=2))
    print('verified',n)
if __name__=='__main__':validate()
