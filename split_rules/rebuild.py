"""Rebuild the three exploratory cohorts from uncorrected daily counts prepared by source.py."""
from pathlib import Path
from datetime import date
from bisect import bisect_right
from collections import Counter
import os,json,math
import pandas as pd

ROOT=Path(__file__).resolve().parent
CACHE=Path(os.environ.get('RAW',ROOT/'cache'))
def day(s):return date.fromisoformat(s).toordinal()
def iso(n):return date.fromordinal(n).isoformat()

def collect(ds,c):
    tier=c['source_tier']
    h=pd.read_parquet(CACHE/(ds+'_news.parquet'))
    p=pd.read_parquet(CACHE/(ds+'_'+tier+'_price.parquet'))
    counts=Counter({(s,day(t)):n for s,t,n in zip(h.ticker,h.date,h[tier])})
    intervals=[(part,day(a),day(b)) for part,(a,b) in c['intervals'].items()]
    rows=[]
    for s,g in p.groupby('ticker'):
        g=g.sort_values('date')
        days=[day(x) for x in g.date]
        ret=g.r.to_list()
        for i in range(1,len(days)):
            T,D=days[i-1],days[i]
            a=T if c['split_by']=='T' else D
            split=next((nm for nm,left,right in intervals if left<=a<right),None)
            if split is None:continue
            if ret[i]>=c['up_inclusive']:y=1
            elif ret[i]<=c['down_inclusive']:y=0
            else:continue
            if c['news_filter']=='work_T':
                if i<5 or not math.isfinite(ret[i-5]):continue
                daily=[counts[s,T]]
            else:
                start=bisect_right(days,D-5)
                if start==0 or not math.isfinite(ret[start-1]):continue
                groups=days[start:i+1]
                if c['news_filter']=='sn_min':
                    daily=[0]*len(groups)
                    for j in range(D-5,D):
                        daily[bisect_right(groups,j)]+=counts[s,j]
                elif c['news_filter']=='sn_calendar_min':
                    daily=[counts[s,j] for j in range(D-5,D)]
                else:raise ValueError('Unknown news filter')
            if min(daily)<c['minimum']:continue
            rows.append([ds,tier,s,iso(T),iso(D),split,y])
    return pd.DataFrame(rows,columns=['dataset','tier','ticker','T','D','split','y'])

if __name__=='__main__':
    for ds,c in json.loads((ROOT/'rules.json').read_text()).items():
        keys=collect(ds,c)
        previous=pd.read_csv(ROOT/(ds+'_diagnostic_keys.csv'),keep_default_na=False)
        pd.testing.assert_frame_equal(keys,previous)
        assert not keys.duplicated(['ticker','D']).any()
        print(ds,len(keys),'matched',keys.groupby('split').y.agg(['size','sum']).to_dict())
