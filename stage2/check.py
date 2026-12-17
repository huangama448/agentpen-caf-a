"""No optimization or sampling. Check all publicly specified price windows. Compare supplied author rows if available."""
from prepare import ROOT,AP,US,CN,ALL,save,digest,dump
import argparse,sys
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
def triplet(a):
    n=len(a);up=int(a.y.sum())
    return (n,up,n-up)
def verify(ds,a):
    out=ROOT/ds
    prices=pd.read_parquet(out/'prices.parquet')
    assert not prices.duplicated(['ticker','date']).any()
    # Independent verification on the market-wide trading calendar. No simulated observations.
    p=prices.pivot(index='date',columns='ticker',values='adjclose').sort_index()
    ok=p.rolling(6).count().eq(6) & p.shift(-1).notna()
    m=targets[targets.dataset==ds]
    ok=ok.loc[(ok.index>=m.start.min())&(ok.index<m.end_exclusive.max())]
    ii,jj=ok.to_numpy().nonzero()
    expected=pd.DataFrame({'T':ok.index.to_numpy()[ii],'ticker':ok.columns.to_numpy()[jj]})
    dates=p.index.to_numpy()
    i=np.searchsorted(dates,expected['T'].to_numpy())
    expected['D']=dates[i+1]
    expected['prev_of_window']=dates[i-5]
    expected['first_price']=dates[i-4]
    expected['y']=(p.to_numpy()[i+1,jj]>p.to_numpy()[i,jj]).astype(int)
    expected['split']=np.select([expected['T'].lt(v) for v in m.end_exclusive],m.split.tolist(),default='outside')
    assert len(a)==len(expected)==len(a.merge(expected,how='inner',validate='one_to_one'))
    assert not a.duplicated(['ticker','T']).any() and (a.sid==a.ticker+'|'+a['T']).all()
    # Validate title window independently with binary search over publication dates.
    h=pd.read_parquet(out/'headlines.parquet',columns=['ticker','date','hid'])
    assert h.hid.is_unique and (h.date<m.end_exclusive.max()).all()
    by={s:np.sort(g.date.to_numpy(dtype='datetime64[D]')) for s,g in h.groupby('ticker')}
    for s,g in a.groupby('ticker'):
        seq=by.get(s,np.array([],dtype='datetime64[D]'))
        start=np.searchsorted(seq,g.prev_of_window.to_numpy(dtype='datetime64[D]'),side='right')
        stop=np.searchsorted(seq,g['T'].to_numpy(dtype='datetime64[D]'),side='right')
        assert np.array_equal(stop-start,g.news_count.to_numpy())
    assert (a.covered_days.between(0,5)).all()
    assert (a.news_count.ge(a.covered_days)).all()
    return dict(tickers=int(a.ticker.nunique()),candidate_rows=len(a),news_hids=len(h),
        with_news=int(a.news_count.gt(0).sum()),with_news_stocks=int(a.loc[a.news_count.gt(0),'ticker'].nunique()),
        repeated_key_rows=int(a.sid.duplicated().sum()),boundary_count=int(a.cross_boundary.sum()),
        candidate_keys_sha256=digest(out/'candidate_keys.csv.gz'),independent_check='passed')

def audit(manifest=None):
    details=[]; stats={}; candidates=[]
    for ds in ALL:
        out=ROOT/ds
        a=pd.read_parquet(out/'paper_windows.parquet')
        stats[ds]=verify(ds,a)
        a['dataset']=ds
        candidates.append(a)
        stock=pd.read_parquet(out/'stocknet_candidate.parquet')
        for r in targets[targets.dataset==ds].itertuples(index=False):
            subset=a[a.split==r.split]
            controls=[
                ('agentpen_price_window',subset),
                ('window_with_news',subset[subset.news_count.gt(0)]),
                ('news_each_session',subset[subset.covered_days.eq(5)]),
                ('no_cross_boundary',subset[~subset.cross_boundary]),
                ('stocknet_separate',stock[stock.split==r.split])]
            for rule,g in controls:
                n,u,d=triplet(g)
                details.append(dict(dataset=ds,split=r.split,rule=rule,n=n,up=u,down=d,paper_n=r.paper_n,paper_up=r.paper_up,
                    paper_down=r.paper_down,diff_n=n-r.paper_n,diff_up=u-r.paper_up,diff_down=d-r.paper_down,
                    match=(n,u,d)==(r.paper_n,r.paper_up,r.paper_down)))
    diffs=pd.DataFrame(details)
    diffs.to_csv(ROOT/'all_checks.csv',index=False)
    diffs=diffs[diffs.rule=='agentpen_price_window']
    diffs.to_csv(ROOT/'table1_check.csv',index=False)
    dump(ROOT/'verified.json',stats)
    result=dict(direct_splits_matched=int(diffs.match.sum()),total_splits=len(diffs),
        author_manifest_provided=False,verified_author_rows=False,training_allowed=False,
        status='BLOCKED_MISSING_AUTHOR_KEYS')
    # Never use labels to pick which rows survive. Only a reference key set supplied by the authors can define the cohort.
    if manifest is not None:
        cols=['dataset','ticker','T','D','split','y']
        ids=['dataset','ticker','T']
        ref=pd.read_csv(manifest,dtype=str,keep_default_na=False)
        if not set(cols)<=set(ref): raise ValueError('required columns: '+','.join(cols))
        ref=ref[cols].copy()
        if ref.duplicated(ids).any() or not set(ref.y)<=set(['0','1']):raise ValueError('duplicate reference keys or invalid labels')
        ref.y=ref.y.astype(int)
        if not set(ref.dataset)<=set(ALL) or not set(ref.split)<=set(targets.split):raise ValueError('unknown dataset or split')
        counts=all(triplet(ref[(ref.dataset==t.dataset)&(ref.split==t.split)])==(t.paper_n,t.paper_up,t.paper_down) for t in targets.itertuples())
        join=ref.merge(pd.concat(candidates,ignore_index=True)[cols],how='left',on=ids,indicator=True,suffixes=('_ref','_local'),validate='one_to_one')
        bad=join._merge.ne('both')|join.D_ref.ne(join.D_local)|join.split_ref.ne(join.split_local)|join.y_ref.ne(join.y_local)
        join[bad].to_csv(ROOT/'author_mismatches.csv',index=False)
        verified=bool(counts and not bad.any())
        result.update(author_manifest_provided=True,manifest_sha256=digest(manifest),
            verified_author_rows=verified,matched_counts=bool(counts),row_mismatches=int(bad.sum()),
            status='ROW_MATCH_CHECK_NEWS_INPUTS' if verified else 'BLOCKED_AUTHOR_MISMATCH')
        if verified:
            ref.sort_values(ids).to_csv(ROOT/'common_author_keys.csv',index=False)
    dump(ROOT/'alignment_status.json',result)
    print(diffs[['dataset','split','n','up','down','paper_n','paper_up','paper_down']].to_string(index=False))
    print(result)
    return result
targets=pd.read_csv(ROOT/'targets.csv')
assert (targets.paper_up+targets.paper_down==targets.paper_n).all()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--author-keys',type=Path)
    args=parser.parse_args()
    for name in ['alignment_status.json','common_author_keys.csv','author_mismatches.csv']:
        (ROOT/name).unlink(missing_ok=True)
    status=audit(args.author_keys)
    sys.exit(0 if status['verified_author_rows'] else 2)
