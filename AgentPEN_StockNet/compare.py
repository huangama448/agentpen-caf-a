"""Audit the two publicly released text corpora against the StockNet price calendar.
Call python3 compare.py /path/to/repro. Only the standard library is required.
No training, label-driven sample selection, text export, or remote requests.
"""
from pathlib import Path
import csv,json,sys,re,ast,hashlib,math
from datetime import date,timedelta
from bisect import bisect_right
from collections import Counter,defaultdict
from email.utils import parsedate_to_datetime
root=Path(sys.argv[1]).resolve()
home=Path(__file__).resolve().parent
sources=[root/'upstream'/s for s in ['stocknet-dataset','AgentPEN-US']]
vocab=set(json.loads((root/'stocknet_tf115/res/vocab.txt').read_text()))
syms=list(sorted(p.stem for p in (sources[0]/'price/preprocessed').glob('*.txt')))
assert len(syms)==88
split=['train','dev','test']
cuts=[date.fromisoformat(d) for d in ['2014-01-01','2015-08-01','2015-10-01','2016-01-01']]
counts=Counter()
published=Counter()
rawstats={}
availability={}
for base in sources:
    sign=base.name
    stats=Counter()
    normal=Counter()
    day_table=defaultdict(Counter)
    none=[]
    for sym in syms:
        stock_path=base/'tweet/preprocessed'/sym
        if not stock_path.exists():
            none.append(sym)
            continue
        for fp in sorted(stock_path.iterdir()):
            if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',fp.name): continue
            d=date.fromisoformat(fp.name)
            stats['files']+=1
            num=0
            for line in fp.open():
                rec=json.loads(line)
                tokens=rec['text']
                stats['lines']+=1
                if not tokens:continue
                assert isinstance(tokens,list)
                stats['records']+=1
                stats['one_token']+=int(len(tokens)==1)
                stats['contains_space_as_one']+=int(len(tokens)==1 and ' ' in tokens[0])
                words=tokens[:40]
                stats['tokens']+=len(words)
                stats['unknown_tokens']+=sum(w not in vocab for w in words)
                stats['all_unknown']+=int(all(w not in vocab for w in words))
                num+=1
                if sign=='AgentPEN-US':
                    title=' '.join(tokens)
                    alt=re.findall("[a-z]+(?:'[a-z]+)?|[0-9]+|[^a-z0-9\\s]",title.lower())[:40]
                    stats['resplit_total']+=len(alt)
                    stats['resplit_unknown']+=sum(w not in vocab for w in alt)
                    stats['resplit_all_unknown']+=int(all(w not in vocab for w in alt))
                    try: actual=parsedate_to_datetime(rec['created_at']).date()
                    except (ValueError,TypeError,OverflowError,KeyError,AttributeError):
                        stats['missing_date']+=1
                        continue
                    delta=(actual-d).days
                    normal[delta]+=1
                    day_table[sym][actual]+=1
            if num:availability.setdefault(sign,defaultdict(Counter))[sym][d]=num
    rawstats[sign]=dict(stats=stats,missing=none,file_date_comparison=dict(earlier=sum(n for k,n in normal.items() if k<0),same=normal[0],later=sum(n for k,n in normal.items() if k>0)),offset_days=normal)
    if sign=='AgentPEN-US':
        availability['AgentPEN-date-GMT']=day_table
    print(sign,stats,none,rawstats[sign]['file_date_comparison'],flush=True)
(home/'file_audit.json').write_text(json.dumps(rawstats,indent=2))
def text_days(sym,t,days,table):
    aligned=[0]*len(days)
    for lag in range(5,0,-1):
        d=t-timedelta(days=lag)
        aligned[bisect_right(days,d)]+=table[sym][d]
    return sum(n>0 for n in aligned),sum(aligned)
rows=[]
for sym in syms:
    fp=[src/'price/preprocessed'/(sym+'.txt') for src in sources]
    assert fp[0].read_bytes()==fp[1].read_bytes()
    prices=[(date.fromisoformat(l.split()[0]),float(l.split()[1])) for l in fp[0].read_text().splitlines()]
    assert all(x[0]>y[0] for x,y in zip(prices,prices[1:]))
    for i,(t,mv) in enumerate(prices):
        if not cuts[0]<=t<cuts[-1] or prices[-1][0]>t-timedelta(days=5):continue
        phase=split[bisect_right(cuts,t)-1]
        days=[p for p,_ in reversed(prices[i:i+5]) if p>t-timedelta(days=5)]
        r={'sid':sym+'|'+t.isoformat(),'symbol':sym,'target_date':t.isoformat(),'split':phase,'up':int(mv>0),
           'price_filter':int(not (-.005<=mv<.0055)),'trading_days':len(days)}
        for corpus,short in zip(['stocknet-dataset','AgentPEN-US','AgentPEN-date-GMT'],['acl','ap','ap_gmt']):
            k,qty=text_days(sym,t,days,availability[corpus])
            r[short+'_covered_days']=k
            r[short+'_full']=int(k==len(days))
            r[short+'_any']=int(k>0)
        rows.append(r)
assert len(rows)==len({r['sid'] for r in rows})
def save(filename,data):
    with (home/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
save('public_sample_keys.csv',rows)
summary=[]
for phase in split:
    sub=[r for r in rows if r['split']==phase]
    for tag,rule in [
        ('price_calendar',lambda r:True),
        ('price_filter',lambda r:r['price_filter']),
        ('ACL_strict',lambda r:r['price_filter'] and r['acl_full']),
        ('AgentPEN_strict',lambda r:r['price_filter'] and r['ap_full']),
        ('AgentPEN_full_without_movement_threshold',lambda r:r['ap_full']),
        ('AgentPEN_any',lambda r:r['price_filter'] and r['ap_any']),
        ('AgentPEN_GMT_strict',lambda r:r['price_filter'] and r['ap_gmt_full']),
        ('joint_strict',lambda r:r['price_filter'] and r['acl_full'] and r['ap_full']),
        ('ACL_only',lambda r:r['price_filter'] and r['acl_full'] and not r['ap_full']),
        ('AgentPEN_only',lambda r:r['price_filter'] and not r['acl_full'] and r['ap_full']),
        ('ACL_strict_excl_dec31',lambda r:r['price_filter'] and r['acl_full'] and r['target_date']!='2015-12-31')]:
        kept=[r for r in sub if rule(r)]
        n=len(kept)
        up=sum(r['up'] for r in kept)
        summary.append(dict(split=phase,rule=tag,n=n,up=up,down=n-up,up_pct=round(100*up/n,3) if n else None))
    n,up={'train':(4971,2569),'dev':(671,329),'test':(984,562)}[phase]
    summary.append(dict(split=phase,rule='AgentPEN_paper_table1',n=n,up=up,down=n-up,up_pct=round(100*up/n,3)))
save('compare_counts.csv',summary)
print(*summary,sep='\n')
