"""Separate the published bytes from the indexing convention. All clocks follow the original file days."""
from source import *
from itertools import permutations
PFX=['C-PJ','CTA-PB','SPG-PJ','WFC-PL']
NEWS=['C','DDpA','SPG','WFC']
ALIAS={'恒立液压':'恒力液压','中国中免':'中国中兔'}
CASE={'Unp':'UNP','snap':'SNAP'}
ALLPAIRS=list(permutations(NEWS))
COHORTS=[(AP,'release'),(US,'raw'),(US,'release'),(CN,'raw'),(CN,'release')]
F_SESSION=['sess_total','sess_min','sess_days','sess_T','work_total','work_min','work_T','cal_total','cal_min','cal_days']
F_SN=['sn_min','sn_total','sn_days','sn_total_cap','sn_calendar_min','sn_calendar_total']
F_ALL=['any']+F_SESSION+F_SN
def utc(arr):
    return np.asarray(arr,dtype='datetime64[D]').astype('int32')
def limits(ds):
    # No label targets are accessed here.
    a=pd.read_csv(HERE/'targets.csv',usecols=['dataset','start','end_exclusive'])
    a=a[a.dataset==ds]
    return utc(list(a.start)+[a.end_exclusive.iloc[-1]])
def make_stock(a,x,ds,source,link):
    ps=a.sort_values('date')
    d=utc(ps.date)
    r=ps.r.to_numpy()
    symbols=ps.ticker.values[0]
    cuts=limits(ds)
    assert np.all(np.diff(d)>0)
    window=(d>=cuts[0]-16)&(d<=cuts[-1]+16)
    # Keep all target days, including the session immediately following a split.
    i=np.flatnonzero(window & np.isfinite(r))
    i=i[(i>0)&(d[i]>=cuts[0])&(d[i]<cuts[-1]+15)]
    if not len(i):return None
    D=d[i];T=d[i-1]
    start=int(d[0])-50
    daily=np.zeros(int(d[-1])-start+1,dtype=np.int32)
    market=np.zeros_like(daily,dtype=bool)
    market[d-start]=True
    if x is not None:
        news_date=utc(x.date)-start
        ok=(news_date>=0)&(news_date<len(daily))
        assert len(news_date)==len(np.unique(news_date))
        daily[news_date[ok]]=x[source].to_numpy()[ok]
    last=np.cumsum(daily,dtype='int64')
    sess_end=d-start
    bins=np.diff(last[sess_end],prepend=last[sess_end[0]])
    # Released prices contain returns, hence the first row can serve as input.
    # On raw prices the first row has no denominator, so require one earlier quote.
    if source=='release':bins[0]=daily[sess_end[0]]
    can5=(i>=5) & np.isfinite(r[np.maximum(0,i-5)])
    price_pass=(r<-.005)|(r>=.0055)
    ix=np.maximum(0,i[:,None]-np.arange(5,0,-1))
    sess=bins[ix]
    work=daily[sess_end[ix]]
    cal=daily[(T-start)[:,None]-np.arange(4,-1,-1)]
    begin=np.searchsorted(d,D-4)
    can_sn=(begin>0)&np.isfinite(r[np.maximum(0,begin-1)])
    # DataPipe: news from [D-5,D) goes into the first trading date strictly after its file date.
    j=(D-start)[:,None]-np.arange(5,0,-1)
    counts=daily[j]
    ranks=np.column_stack([np.zeros(len(i),dtype=int),np.cumsum(market[j[:,1:]],axis=1)])
    mat=np.zeros_like(counts)
    np.add.at(mat,(np.arange(len(i))[:,None],ranks),counts)
    assert np.array_equal(ranks[:,-1]+1,i-begin+1)
    minimum=np.where(np.arange(5)[None,:]<=ranks[:,-1,None],mat,10**8).min(axis=1)
    assert np.array_equal(mat.sum(axis=1),counts.sum(axis=1))
    rec=dict(ticker=symbols,link=link,T=T,D=D,phase_T=np.searchsorted(cuts,T,'right')-1,phase_D=np.searchsorted(cuts,D,'right')-1,
             r=r[i],y=(r[i]>0).astype('int8'),valid5=can5,validSN=can_sn,past_ok=price_pass[ix].sum(axis=1),
             sess_total=sess.sum(axis=1),sess_min=sess.min(axis=1),sess_days=(sess>0).sum(axis=1),sess_T=sess[:,-1],
             work_total=work.sum(axis=1),work_min=work.min(axis=1),work_T=work[:,-1],
             cal_total=cal.sum(axis=1),cal_min=cal.min(axis=1),cal_days=(cal>0).sum(axis=1),
             sn_total=mat.sum(axis=1),sn_min=minimum,sn_days=(mat>0).sum(axis=1),
             sn_total_cap=np.minimum(mat,30).sum(axis=1),sn_calendar_min=counts.min(axis=1),sn_calendar_total=counts.sum(axis=1))
    rec['sess_pass']=can5 & (sess.min(axis=1)>0)
    rec['sn_pass']=can_sn & (minimum>0)
    return pd.DataFrame(rec)
def construct(ds,tier):
    px=read(ds+'_'+tier+'_price')
    hh=read(ds+'_news')
    hh=hh[hh[tier]>0]
    heads={s:g for s,g in hh.groupby('ticker')}
    base=[];extra=[]
    for sym,ps in px.groupby('ticker'):
        b=make_stock(ps,heads.get(sym),ds,tier,sym if sym in heads else 'NO_MATCH')
        if b is not None:base.append(b)
        if ds==CN and tier=='raw' and sym in ALIAS:
            extra.append(make_stock(ps,heads[ALIAS[sym]],ds,tier,ALIAS[sym]))
        if ds==US and sym in CASE:
            extra.append(make_stock(ps,heads[CASE[sym]],ds,tier,CASE[sym]))
        if ds==US and sym in PFX:
            for target in NEWS:
                extra.append(make_stock(ps,heads[target],ds,tier,target))
    df=pd.concat(base,ignore_index=True)
    assert not df.duplicated(['ticker','D']).any()
    save(df,ds+'_'+tier+'_base')
    if extra:
        save(pd.concat(extra,ignore_index=True),ds+'_'+tier+'_extra')
    print(ds,tier,len(df),len(set(px.ticker)&set(heads)),set(px.ticker)-set(heads),flush=True)
def views(ds,tier,include_optional=False):
    df=read(ds+'_'+tier+'_base')
    yield 'literal',df
    if ds==CN and tier=='raw':
        ex=read(ds+'_'+tier+'_extra')
        direct=df[df.link!='NO_MATCH']
        assert direct.ticker.nunique()==298
        yield 'alias300',pd.concat([direct,ex],ignore_index=True)
    if ds!=US:return
    ex=read(ds+'_'+tier+'_extra')
    direct=df[df.link!='NO_MATCH']
    case=pd.concat([direct,ex[ex.ticker.isin(CASE)]],ignore_index=True)
    assert direct.ticker.nunique()==104 and case.ticker.nunique()==106
    yield 'matched104',direct
    yield 'case106',case
    groups={(s,t):g for (s,t),g in ex.groupby(['ticker','link'])}
    for k,perm in enumerate(ALLPAIRS if include_optional else ALLPAIRS[:1]):
        z=pd.concat([case]+[groups[s,t] for s,t in zip(PFX,perm)],ignore_index=True)
        assert len(z)==len(df)
        yield 'hyp%02d'%k,z
def axes(frame):
    for axis in ['T','D','SN']:
        phase=frame['phase_'+('T' if axis=='T' else 'D')].to_numpy()
        eligible=frame['validSN' if axis=='SN' else 'valid5'].to_numpy()
        active=eligible&(phase>=0)&(phase<3)
        yield axis,frame[active],phase[active],['any']+(F_SN if axis=='SN' else F_SESSION)
if __name__=='__main__':
    write({f'hyp{k:02d}':dict(zip(PFX,p)) for k,p in enumerate(ALLPAIRS)},'ticker_sensitivity_only')
    for ds,tier in COHORTS:construct(ds,tier)
