"""Inspect released AgentPEN-US time fields. No output headline text."""
import csv,sys,json,ast,re
from collections import Counter,defaultdict
from datetime import date,timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from bisect import bisect_right
root=Path(sys.argv[1]).resolve()
here=Path(__file__).resolve().parent
base=root/'upstream/AgentPEN-US'
c=Counter()
years=Counter()
titles=set()
good_titles=set()
days=defaultdict(list)
all_raw_dates=0
stock_dates=defaultdict(Counter)
for fp in sorted((base/'tweet/preprocessed').glob('*/*')):
    sym=fp.parent.name
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',fp.name):continue
    day=date.fromisoformat(fp.name)
    raw=base/'tweet/raw'/sym/(fp.name+'.txt')
    raw_dates=re.findall(r"""['"]created_at['"]:\s*['"]([^'"]+ GMT)['"]""",raw.read_text(errors='replace'))
    pre_dates=[]
    for line in fp.open():
        r=json.loads(line)
        if not r['text']:continue
        pre_dates.append(r['created_at'])
        text=' '.join(r['text'])
        titles.add(text)
        t=parsedate_to_datetime(r['created_at']).date()
        years[t.year]+=1
        days[sym,day].append(t)
        stock_dates[sym]['records']+=1
        if t>day:
            stock_dates[sym]['later']+=1
        else:
            good_titles.add(text)
    c['raw_files']+=int(raw.is_file())
    c['raw_date_lists_match']+=int(raw_dates==pre_dates)
    c['raw_dates_matching_multiset']+=sum((Counter(raw_dates)&Counter(pre_dates)).values())
    c['raw_timestamp_count']+=len(raw_dates)
    if all(t>day for t in days[sym,day]): c['only_later']+=1
    elif any(t>day for t in days[sym,day]): c['mixed']+=1
    else: c['only_current_or_earlier']+=1
c['unique_titles']=len(titles)
c['unique_non_later_titles']=len(good_titles)
c['stocks_w_later']=sum(int(v['later']>0) for v in stock_dates.values())
print(c,years,flush=True)
(home:=here/'date_check.json').write_text(json.dumps(dict(counts=c,by_created_year=years,by_ticker=stock_dates),indent=2))
all_prices={}
for fp in (base/'price/preprocessed').glob('*.txt'):
    all_prices[fp.stem]={date.fromisoformat(line.split()[0]) for line in fp.open()}
out=[]
for r in csv.DictReader((here/'public_sample_keys.csv').open()):
    sym=r['symbol']
    t=date.fromisoformat(r['target_date'])
    ts=[t-timedelta(days=i) for i in range(4,-1,-1) if t-timedelta(days=i) in all_prices[sym]]
    assert len(ts)==int(r['trading_days'])
    msg=[[] for _ in ts]
    for lag in range(5,0,-1):
        d=t-timedelta(days=lag)
        bucket=bisect_right(ts,d)
        msg[bucket].extend(days.get((sym,d),[])[:30])
    used=[group[:30] for group in msg]
    assert bool(int(r['ap_full']))==all(used)
    r['future_any']=int(any(dt>=t for group in used for dt in group))
    r['future_only']=int(bool(sum(map(len,used))) and all(dt>=t for group in used for dt in group))
    r['covered_after_date_check']=int(all(any(dt<t for dt in group) for group in used))
    out.append(r)
with (here/'public_sample_keys.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
checks=[]
for phase in ['train','dev','test']:
    s=[r for r in out if r['split']==phase and int(r['price_filter']) and int(r['ap_full'])]
    for group,fn in [('filename',lambda a:True),('has_later',lambda a:a['future_any']),('only_later',lambda a:a['future_only']),
             ('remove_later_keep_filename',lambda a:a['covered_after_date_check']),('reject_if_later',lambda a:not a['future_any'])]:
        subset=[r for r in s if fn(r)]
        n=len(subset)
        p=sum(int(r['up']) for r in subset)
        checks.append(dict(split=phase,rule=group,n=n,up=p,down=n-p))
print(*checks,sep='\n')
with (here/'date_windows.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
