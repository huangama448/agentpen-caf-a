"""Attach the published file days to the previous diagnostic sample keys. No score-based sample selection."""
from pathlib import Path
from datetime import date,timedelta
from bisect import bisect_right
from collections import defaultdict
import pandas as pd
import hashlib,json

here=Path(__file__).resolve().parent
import os
data=Path(os.environ.get('RAW',here.parent/'split_rules/cache'))
keyfile=here.parent/'split_rules/AgentPEN-US_diagnostic_keys.csv'
assert keyfile.read_bytes()==(here.parent/'closest_4811'/keyfile.name).read_bytes()
keys=pd.read_csv(keyfile)
assert len(keys)==6632 and not keys.duplicated(['ticker','D']).any()
dates={s:sorted(date.fromisoformat(t) for t in g.date) for s,g in pd.read_parquet(data/'AgentPEN-US_release_price.parquet').groupby('ticker')}
head=pd.read_parquet(here/'alignment.parquet').sort_values(['ticker','date','line'])
news=defaultdict(list)
for row in head.itertuples():
    news[row.ticker,date.fromisoformat(row.date)].append(row.hid)
qty=pd.read_parquet(data/'AgentPEN-US_news.parquet')
assert {(r.ticker,date.fromisoformat(r.date)):r.release for r in qty.itertuples() if r.release}=={k:len(v) for k,v in news.items()}
rows=[]
for i,k in enumerate(keys.itertuples(index=False)):
    t=k.ticker
    end=date.fromisoformat(k.D)
    ticks=dates[t]
    lo=bisect_right(ticks,end-timedelta(days=5))
    bins=ticks[lo:bisect_right(ticks,end)]
    assert bins[-1]==end and ticks[ticks.index(end)-1].isoformat()==k.T
    by_bin={b:[] for b in bins}
    for lag in range(5,0,-1):
        d=end-timedelta(days=lag)
        by_bin[bins[bisect_right(bins,d)]].extend(news.get((t,d),[]))
    for b,members in by_bin.items():
        assert len(members)>=2
        rows.extend((i,t,k.D,k.split,b.isoformat(),n,h) for n,h in enumerate(members,1))
w=pd.DataFrame(rows,columns=['sample_index','ticker','D','sample_split','trading_bin','rank_in_bin','hid'])
w['in_first_30']=w.rank_in_bin.le(30)
assert not w.duplicated(['sample_index','hid']).any() and w.sample_index.nunique()==len(keys)
w.to_parquet(here/'window_titles.parquet',index=False,compression='zstd')
keys.rename_axis('sample_index').to_csv(here/'sample_keys.csv',index=True)
m=w.merge(head[['hid','misdated_future','date']],on='hid',how='left',validate='m:1')
assert m.date.notna().all()
lag=(pd.to_datetime(m.D)-pd.to_datetime(m.date)).dt.days
assert lag.between(1,5).all()
d={'key_sha256':hashlib.sha256(keyfile.read_bytes()).hexdigest(),'samples':len(keys),'all_links':len(m),'distinct_headlines':m.hid.nunique(),'after_cap_links':int(m.in_first_30.sum()),'after_cap_distinct_headlines':m[m.in_first_30].hid.nunique(),'samples_with_future':int(m.groupby('sample_index').misdated_future.any().sum()),'splits':keys.split.value_counts().to_dict()}
print(d)
(here/'mapping.json').write_text(json.dumps(d,indent=2))
