"""Rebuild ACL18 keys with the public source's trading day and price filters.
Usage: python3 audit.py /path/to/repro   (standard library only)
A "changed" row stores a different number of tokens or messages under paper and code caps.
"""
from pathlib import Path
from datetime import date,timedelta
from collections import Counter
from bisect import bisect_right
import ast,csv,json,sys
from functools import lru_cache

root=Path(sys.argv[1]).resolve()
out=Path(__file__).resolve().parent
ds=root/'upstream/stocknet-dataset'
s=(root/'stocknet_tf115/src/config.yml').read_text()
stocks=[x for line in s.split('\nstocks:\n')[1].split('\npaths:')[0].splitlines() if '[' in line for x in ast.literal_eval(line.split(':',1)[1].strip())]
assert len(set(stocks))==len(stocks)==88
phases=['train','dev','test']
dates=[date.fromisoformat(d) for d in ['2014-01-01','2015-08-01','2015-10-01','2016-01-01']]
def split(t):
    return next((k for k in range(3) if dates[k]<=t<dates[k+1]),None)

@lru_cache(None)
def messages(symbol,t):
    fp=ds/'tweet/preprocessed'/symbol/t.isoformat()
    if not fp.exists():return []
    result=[]
    with fp.open() as f:
        for line in f:
            text=json.loads(line)['text']
            if text:result.append(len(text))
            if len(result)==40:break
    return result

def run():
    rows=[]
    seen=set()
    all_dates={}
    for symbol in stocks:
        lines=(ds/'price/preprocessed'/(symbol+'.txt')).read_text().splitlines()
        px=[(date.fromisoformat(l.split()[0]),float(l.split()[1])) for l in lines]
        assert all(px[i][0]>px[i+1][0] for i in range(len(px)-1))
        all_dates[symbol]={p:[t.isoformat() for t,m in px if split(t)==k] for k,p in enumerate(phases)}
        for i,(t,mv) in enumerate(px):
            k=split(t)
            if k is None or -0.005<=mv<0.0055:continue
            start=t-timedelta(days=5)
            if px[-1][0]>start: continue
            ts=[u for u,_ in reversed(px[i:i+5]) if u>start]
            assert ts[-1]==t
            msg=[[] for _ in ts]
            for offset in range(5):
                day=start+timedelta(days=offset)
                msg[bisect_right(ts,day)].extend(messages(symbol,day))
            n=[len(group) for group in msg]
            more_msgs=any(x>30 for x in n)
            fewer_words=any(x>30 for group in msg for x in group[:30])
            key=symbol+'|'+t.isoformat()
            assert key not in seen
            seen.add(key)
            rows.append(dict(sid=key,stock=symbol,date=t.isoformat(),split=phases[k],label=int(mv>0),
              trading_days=len(ts),days_with_text=sum(x>0 for x in n),strict=int(all(n)),any_text=int(any(n)),
              paper_more_tweets=int(more_msgs),paper_fewer_tokens=int(fewer_words),paper_changes_text=int(more_msgs or fewer_words),
              exact_price_boundary=int(mv in (-.005,.0055))))
    with (out/'acl18_keys.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    totals=[]
    for mode,fn in [('price',lambda r:1),('any',lambda r:r['any_text']),('strict',lambda r:r['strict'])]:
        for phase in phases:
            kept=[r for r in rows if r['split']==phase and fn(r)]
            metrics={field:sum(r[field] for r in kept) for field in ['label','paper_more_tweets','paper_fewer_tokens','paper_changes_text','exact_price_boundary']}
            item=dict(rule=mode,split=phase,n=len(kept),**metrics)
            print(item)
            totals.append(item)
    assert [r['n'] for r in totals]==[20339,2555,3720,14187,1871,2632,4987,656,1008]
    assert totals[-1]['label']==579
    with (out/'counts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(totals[0]));w.writeheader();w.writerows(totals)
    return rows,all_dates
if __name__=='__main__':
    run()
