"""Read both published tiers in place. Count every headline without tokenizing, deduplicating or changing dates."""
import pandas as pd, numpy as np
import csv, io, os, hashlib, zipfile, json, re, sys
from pathlib import Path
from collections import defaultdict, Counter
from datetime import date, timedelta
from xml.etree import ElementTree as ET
HERE=Path(__file__).resolve().parent
CACHE=Path(os.environ.get('RAW',HERE/'cache'))
CACHE.mkdir(parents=True,exist_ok=True)
DATA=['AgentPEN-US','CMIN-US','CMIN-CN']
AP,US,CN=DATA
PH=['train','dev','test']
def save(df,n):df.to_parquet(CACHE/(n+'.parquet'),index=False,compression='zstd')
def read(n):return pd.read_parquet(CACHE/(n+'.parquet'))
def write(j,n):(HERE/(n+'.json')).write_text(json.dumps(j,ensure_ascii=False,indent=2)+'\n')
def clean_date(d):
    assert date.fromisoformat(d).isoformat()==d
    return d
def quotedata(b,key):
    if key=='raw':
        d=pd.read_csv(io.BytesIO(b),na_values=['null'],float_precision='round_trip')[['Date','Adj Close','Volume']]
        d.columns=['date','adj','vol']
        d=d.sort_values('date')
        d['r']=d.adj/d.adj.shift(1)-1
    else:
        d=pd.read_csv(io.BytesIO(b),header=None,sep='\t',usecols=[0,1,6],names=['date','r','vol'],float_precision='round_trip')
        d=d.sort_values('date')
    assert d.date.is_unique
    return d
def store_quotes(ds,key,prices):
    df=pd.concat([v.assign(ticker=t) for t,v in prices.items()],ignore_index=True)
    assert df.date.str.match(r'^\d{4}-\d{2}-\d{2}$').all()
    save(df,ds+'_'+key+'_price')
    return {'stocks':len(prices),'records':len(df),'first':df.date.min(),'last':df.date.max(),'missing_return':int(df.r.isna().sum())}
def store_counts(ds,raw,rel):
    for col in [raw,rel]:
        assert all(k[1]==clean_date(k[1]) for k in col)
    records=pd.DataFrame([(s,d,raw[s,d],rel[s,d]) for s,d in sorted(set(raw)|set(rel))],columns=['ticker','date','raw','release'])
    save(records,ds+'_news')
    diff=records[records.raw!=records.release]
    diff.to_csv(HERE/(ds+'_count_differences.csv'),index=False)
    return dict(raw_titles=sum(raw.values()),release_titles=sum(rel.values()),raw_companies=len({k[0] for k in raw}),release_companies=len({k[0] for k in rel}),raw_days=len(raw),release_days=len(rel),different_days=len(diff))
def extract_ap():
    src=Path(os.environ['ORIGINAL_AP'])
    h=hashlib.sha256()
    def loadfile(f):
        b=f.read_bytes()
        h.update(str(f.relative_to(src)).encode()+b'\0'+b)
        return b
    raw=Counter();rel=Counter();bad=Counter();yr=Counter()
    for f in sorted((src/'tweet/raw').glob('*/*.txt')):
        b=loadfile(f)
        stamps=re.findall(rb"""['"]created_at['"]:\s*['"]([^'"]+ GMT)['"]""",b)
        s=f.parent.name
        d=f.stem
        raw[s,d]=len(stamps)
        for stamp in stamps:
            y=int(stamp.split()[-3])
            yr[y]+=1
            if y>2016:bad[s]+=1
    for f in sorted((src/'tweet/preprocessed').glob('*/*')):
        if re.fullmatch(r'\d{4}-\d\d-\d\d',f.name):
            rel[f.parent.name,f.name]=sum(1 for l in loadfile(f).splitlines() if l.strip())
    assert raw==rel
    px={f.stem:quotedata(loadfile(f),'release') for f in sorted((src/'price/preprocessed').glob('*.txt'))}
    info=store_counts(AP,raw,rel)
    info.update(release_price=store_quotes(AP,'release',px),years=dict(yr),post2016_by_name=dict(bad),sha256=h.hexdigest())
    print(AP,info,flush=True)
    write(info,'source_'+AP)
def xlsx_dates(b):
    # Column A, including first row. Read XML rather than letting a library infer a header from a headline.
    with zipfile.ZipFile(io.BytesIO(b)) as wb:
        ss=ET.fromstring(wb.read('xl/sharedStrings.xml'))
        txt=[''.join(el.itertext()).strip() for el in ss]
        xml=wb.read('xl/worksheets/sheet1.xml')
        matches=re.findall(rb'<c r="A[0-9]+"([^>]*)><v>([^<]+)</v></c>',xml)
        assert len(matches)==xml.count(b'<row '),(len(matches),xml.count(b'<row '))
        return [clean_date(txt[int(q)]) if b't="s"' in flag else (date(1899,12,30)+timedelta(days=int(float(q)))).isoformat() for flag,q in matches]
def extract_cm():
    path=Path(os.environ['CMIN_ZIP'])
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    assert sha=='ed6cf9b47905f7479ba1429419e87d66b42698228a5a056469dcc71ce4ed0986'
    with zipfile.ZipFile(path) as z:
        assert z.comment.decode()=='3f571a53b81d8f3ea7b3afb9877bdbdbeae54c97'
        for ds in ([CN] if "cn_only" in sys.argv else [US,CN]):
            prefix=z.namelist()[0]+ds+'/'
            raw=Counter();rel=Counter();px={};pp={}
            for f in z.namelist():
                if not f.startswith(prefix) or f.endswith('/'):continue
                name=f[len(prefix):]
                sym=Path(name).stem
                if name.startswith('news/raw/'):
                    b=z.read(f)
                    if ds==US:
                        df=pd.read_csv(io.BytesIO(b),sep='\t',dtype=str,keep_default_na=False,usecols=['date'])
                        days=[clean_date(x) for x in df.date]
                    else: days=xlsx_dates(b)
                    raw.update((sym,t) for t in days)
                elif name.startswith('news/preprocessed/'):
                    s,d=name.split('/')[-2:]
                    rel[s,d]=sum(bool(l.strip()) for l in z.read(f).splitlines())
                elif name.startswith('price/raw/'):px[sym]=quotedata(z.read(f),'raw')
                elif name.startswith(('price/processed/','price/preprocessed/')):pp[sym]=quotedata(z.read(f),'release')
            if ds==CN:
                ix=defaultdict(set)
                for s,p in px.items():
                    for d,v in zip(p.date,p.vol):
                        if v>0:ix[(d,int(v))].add(s)
                mapped={}
                for s,p in pp.items():
                    volkeys=[(d,int(v)) for d,v in zip(p.date,p.vol) if v>0]
                    assert len(volkeys)>=20
                    match=set.intersection(*(ix[k] for k in volkeys))
                    assert len(match)==1
                    mapped[s]=match.pop()
                assert len(set(mapped.values()))==len(px)==len(pp)==300
                pd.DataFrame(list(mapped.items()),columns=['ticker','raw_code']).to_csv(HERE/'cn_identity.csv',index=False)
                px={t:px[code] for t,code in mapped.items()}
            info=store_counts(ds,raw,rel)
            info.update(raw_price=store_quotes(ds,'raw',px),release_price=store_quotes(ds,'release',pp),sha256=sha)
            write(info,'source_'+ds)
            print(ds,info,flush=True)
if __name__=='__main__':
    if 'ap' in sys.argv:extract_ap()
    if 'cm' in sys.argv:extract_cm()
