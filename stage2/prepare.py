"""Build local datasets. Keep source bytes unchanged, never fit a rule to Table 1."""
import argparse, hashlib, io, json, re, os, zipfile, csv
from collections import Counter, defaultdict
from pathlib import Path
from datetime import date,timezone
from email.utils import parsedate_to_datetime
import numpy as np
import pandas as pd
import pyarrow as pa, pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent
AP='AgentPEN-US'
US='CMIN-US'
CN='CMIN-CN'
ALL=[AP,US,CN]
def digest(f):
    with open(f,'rb') as fin: return hashlib.file_digest(fin,'sha256').hexdigest()
def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
def save(df,path):
    df.to_parquet(path,index=False,compression="zstd")
def write_prices(p,out):
    p=p.sort_values(['ticker','date'],ignore_index=True)
    assert not p.duplicated(['ticker','date']).any()
    for field in ['adjclose','high','low','close']:
        assert (p[field].dropna()>0).all()
    assert (p.high.dropna()>=p.low.dropna()).all()
    prev=p.groupby('ticker').adjclose.shift()
    p['return_raw']=p.adjclose/prev-1
    p['p_close']=p.return_raw
    p['p_high']=p.high/prev-1
    p['p_low']=p.low/prev-1
    p['prev_date']=p.groupby('ticker').date.shift()
    p['next_date']=p.groupby('ticker').date.shift(-1)
    nxt=p.groupby('ticker').adjclose.shift(-1)
    p['y']=(nxt>p.adjclose).astype('Int8').mask(nxt.isna() | p.adjclose.isna())
    # Every next-day label and every normalizer must be contiguous on the market calendar.
    cal=sorted(p.date.unique())
    prev_ok=p.prev_date.eq(p.date.map(dict(zip(cal[1:],cal))))
    next_ok=p.next_date.eq(p.date.map(dict(zip(cal,cal[1:]))))
    p['norm_ok']=prev_ok & np.isfinite(p[['p_close','p_high','p_low']]).all(axis=1)
    p['label_ok']=next_ok & p.y.notna()
    p.loc[~p.norm_ok,['p_close','p_high','p_low']]=np.nan
    p.loc[~p.label_ok,'y']=pd.NA
    save(p,out/'prices.parquet')
    return dict(price_rows=len(p),price_tickers=p.ticker.nunique(),
        raw_missing=int(p.adjclose.isna().sum()),interior_gaps=int((~prev_ok & p.prev_date.notna()).sum()),
        invalid_y=int((~p.label_ok).sum()),invalid_norm=int((~p.norm_ok).sum()))

TOKEN=re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^a-z0-9\s]")
def prepare_ap(repro):
    src=repro/'upstream'/AP
    base=repro/'upstream/stocknet-dataset'
    out=ROOT/AP
    out.mkdir(exist_ok=True)
    vocab=set(json.loads((repro/'stocknet_tf115/res/vocab.txt').read_text()))
    news=[]; counts=Counter(); affected=Counter()
    h=hashlib.sha256()
    for f in sorted((src/'tweet/preprocessed').glob('*/*')):
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',f.name):continue
        t=f.parent.name
        data=f.read_bytes()
        h.update(str(f.relative_to(src)).encode()+b'\0'+data)
        raw=(src/'tweet/raw'/t/(f.name+'.txt')).read_text(errors='replace')
        stamp=re.findall(r"""['"]created_at['"]:\s*['"]([^'"]+ GMT)['"]""",raw)
        stamps=[]
        for i,line in enumerate(data.splitlines(),1):
            a=json.loads(line)
            if not a['text']:continue
            stamps.append(a['created_at'])
            created=parsedate_to_datetime(a['created_at'])
            assert created.tzinfo
            dt=created.astimezone(timezone.utc).date().isoformat()
            s=' '.join(a['text']).strip()
            tok=TOKEN.findall(s.lower())
            assert tok
            bad=dt>='2016-01-01'
            counts['input_titles']+=1
            if dt>f.name:
                assert dt[:4] in ('2023','2024')
                counts['future_misfiled']+=1;affected[t]+=1
            elif dt<f.name:counts['moved_to_earlier_utc']+=1
            else:counts['same_day']+=1
            if not bad:
                counts['all_unknown_before']+=int(not any(w in vocab for w in a['text'][:40]))
                counts['all_unknown_after']+=int(not any(w in vocab for w in tok[:40]))
            news.append((f'AP_{t}_{f.name}_{i}',t,dt,f.name,a['created_at'],s,' '.join(tok),bad))
        assert stamps==stamp, (t,f.name)
        counts['raw_files_verified']+=1
    a=pd.DataFrame(news,columns=['hid','ticker','date','source_file_date','created_at','text','tokens_space','excluded'])
    assert a.hid.is_unique
    bad=a.excluded
    save(a[bad].drop(columns='excluded'),out/'excluded_future.parquet')
    a=a[~bad].drop(columns='excluded').sort_values(['ticker','date'],kind='stable')
    save(a,out/'headlines.parquet')
    ps=[]
    for f in sorted((src/'price/preprocessed').glob('*.txt')):
        assert f.read_bytes()==(base/'price/preprocessed'/f.name).read_bytes()
        raw=base/'price/raw'/(f.stem+'.csv')
        h.update(f.name.encode()+b'\0'+f.read_bytes()+raw.read_bytes())
        p=pd.read_csv(raw,na_values=['null']).rename(columns={'Date':'date','Adj Close':'adjclose','High':'high','Low':'low','Close':'close'})
        p=p[['date','adjclose','high','low','close']].copy()
        p['ticker']=f.stem
        rel=pd.read_csv(f,header=None,sep='\t',usecols=[0,1],names=['date','return_release'])
        p=p.merge(rel,on='date',how='left',validate='one_to_one').sort_values('date')
        delta=(p.adjclose.dropna().pct_change(fill_method=None)-p.return_release).abs()
        assert delta.max()<0.000000501 and delta.count()==len(rel)
        ps.append(p)
    p=pd.concat(ps,ignore_index=True)
    stats=dict(counts,**write_prices(p,out),kept_titles=len(a),kept_tickers=a.ticker.nunique(),
        missing_text_before_correction=sorted(set(p.ticker)-{f.name for f in (src/'tweet/preprocessed').iterdir()}),
        no_eligible_title_tickers=sorted(set(p.ticker)-set(a.ticker)),excluded_tickers_by_count=dict(affected),
        input_sha256=h.hexdigest(),price_files_equal=len(ps),vocab_sha256=digest(repro/'stocknet_tf115/res/vocab.txt'))
    dump(out/'audit.json',stats)
    print(AP,stats,flush=True)

CMIN_COMMIT='3f571a53b81d8f3ea7b3afb9877bdbdbeae54c97'
def prepare_cm_prices(z,ds):
    out=ROOT/ds
    out.mkdir(exist_ok=True)
    root=z.namelist()[0]+ds+'/'
    prices=root+'price/'
    pr=prices+('processed/' if ds==US else 'preprocessed/')
    news=root+'news/preprocessed/'
    tickers={f[len(news):].split('/')[0] for f in z.namelist() if f.startswith(news) and not f.endswith('/')}
    raw={}; rel={}
    for f in z.namelist():
        sym=Path(f).stem
        if f.startswith(pr) and f.endswith('.txt'):
            rel[sym]=pd.read_csv(io.BytesIO(z.read(f)),sep='\t',header=None,usecols=[0,1,6],names=['date','return_release','volume'])
        elif f.startswith(prices+'raw/') and f.endswith('.csv'):
            p=pd.read_csv(io.BytesIO(z.read(f)),encoding='utf-8-sig',na_values=['null'])
            p=p.rename(columns={'Date':'date','Adj Close':'adjclose','High':'high','Low':'low','Close':'close','Volume':'volume'})
            raw[sym]=p[['date','adjclose','high','low','close','volume']].sort_values('date')
    assert len(raw)==len(rel)==len(tickers)==(110 if ds==US else 300)
    mapping={}
    if ds==CN:
        # Match named prices to numeric Yahoo files by volume, not price returns or y.
        index=defaultdict(set)
        for s,p in raw.items():
            for d,v in zip(p.date,p.volume):
                if v>0:index[d,int(v)].add(s)
        for t,r in rel.items():
            keys=[(d,int(v)) for d,v in zip(r.date,r.volume) if v>0]
            assert len(keys)>=20
            choices=set.intersection(*(index[k] for k in keys))
            assert len(choices)==1,(t,len(choices))
            mapping[t]=(next(iter(choices)),t)
        assert len(set(a for a,b in mapping.values()))==300
    else:
        assert set(raw)==set(rel)
        for t in tickers:
            if t in raw:mapping[t]=(t,t)
            elif t in ['UNP','SNAP']:
                s,=[s for s in raw if s.upper()==t]
                mapping[t]=(s,s)
        assert set(tickers)-set(mapping)=={'C','DDpA','SPG','WFC'}
    assert set(mapping)<=tickers
    counters=Counter()
    ps=[]; rows=[]
    for t,(s,r) in sorted(mapping.items()):
        p=raw[s].copy()
        p['ticker']=t
        p['raw_symbol']=s
        a=rel[r]
        x=p.merge(a,on='date',how='left',validate='one_to_one',suffixes=('_raw','_release'))
        have=x.return_release.notna()
        unmatched=int((x.loc[have,'volume_raw']!=x.loc[have,'volume_release']).sum())
        if ds==CN:assert unmatched==0
        assert have.sum()==len(a)
        delta=(x.adjclose.pct_change(fill_method=None)-x.return_release).abs()
        rows.append([t,s,r,len(a),unmatched,int((delta>1e-8).sum()),float(delta.max())])
        counters['different_volume']+=unmatched
        counters['release_returns']+=len(a)
        counters['different_return_gt_1e_8']+=int((delta>1e-8).sum())
        counters['direction_uncheckable']+=int((have & x.adjclose.diff().isna()).sum())
        counters['different_direction']+=int((have & x.adjclose.diff().notna() & ((x.adjclose.diff()>0)!=(x.return_release>0))).sum())
        ps.append(x.drop(columns=['volume_raw','volume_release']))
    pd.DataFrame(rows,columns=['ticker','raw_symbol','processed_symbol','compared','volume_diff','return_diff_gt_1e_8','max_abs_diff']).to_csv(out/'ticker_check.csv',index=False)
    excluded_raw=sorted(set(raw)-{s for s,r in mapping.values()})
    p=pd.concat(ps,ignore_index=True)
    info=dict(**write_prices(p,out),**counters,unpaired_prices=excluded_raw,unpaired_titles=sorted(tickers-set(mapping)),news_symbols=len(tickers),raw_symbols=len(raw),source_commit=CMIN_COMMIT)
    dump(out/'price_check.json',info)
    print(ds,info,flush=True)
    return set(mapping)

def prepare_cm_news(z,ds,paired):
    out=ROOT/ds
    news=z.namelist()[0]+ds+'/news/preprocessed/'
    stats=Counter()
    colon=Counter()
    schema=pa.schema([
        ('hid',pa.string()),('ticker',pa.string()),('date',pa.string()),('source_file_date',pa.string()),
        ('created_at',pa.string()),('text',pa.string()),('tokens',pa.list_(pa.string()))])
    writers={key:pq.ParquetWriter(out/f'{key}.parquet',schema,compression='zstd') for key in ['headlines','excluded']}
    buf={key:[] for key in writers}
    def flush(key):
        if buf[key]:
            writers[key].write_table(pa.Table.from_arrays([pa.array(a,type=field.type) for a,field in zip(zip(*buf[key]),schema)],schema=schema))
            buf[key].clear()
    try:
        for f in z.namelist():
            if not f.startswith(news) or f.endswith('/'):continue
            sym,filename=f[len(news):].split('/')
            stats['files']+=1
            for i,line in enumerate(z.read(f).splitlines(),1):
                if not line.strip():continue
                a=json.loads(line)
                tok=a['text']
                when=a['created_at']
                assert isinstance(tok,list) and isinstance(when,str)
                d=when[:10]
                assert date.fromisoformat(d).isoformat()==d
                text=('' if ds==CN else ' ').join(tok).strip()
                stats['input_titles']+=1
                stats['different_date']+=int(d!=filename)
                reason=('unpaired' if sym not in paired else 'out_of_range' if not '2018-01-01'<=d<'2022-01-01' else 'empty' if not text else 'kept')
                stats[reason]+=1
                if reason=='unpaired':colon[sym]+=1
                key='headlines' if reason=='kept' else 'excluded'
                buf[key].append((f'{ds}_{sym}_{filename}_{i}',sym,d,filename,when,text,tok))
                if len(buf[key])>=30000: flush(key)
        for key in writers: flush(key)
    finally:
        for w in writers.values(): w.close()
    info=dict(json.loads((out/'price_check.json').read_text()),**stats,excluded_titles_by_ticker=dict(colon))
    dump(out/'audit.json',info)
    print(ds,stats,flush=True)
def prepare_cm(path,datasets):
    with zipfile.ZipFile(path) as z:
        assert z.comment.decode()==CMIN_COMMIT
        for ds in datasets:
            prepare_cm_prices(z,ds)
        for ds in datasets:
            prepare_cm_news(z,ds,set(pd.read_csv(ROOT/ds/'ticker_check.csv',keep_default_na=False).ticker))
    dump(ROOT/'cmin_source.json',dict(commit=CMIN_COMMIT,sha256=digest(path),url='https://codeload.github.com/BigRoddy/CMIN-Dataset/zip/'+CMIN_COMMIT))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repro',type=Path)
    ap.add_argument('--cmin',type=Path)
    args=ap.parse_args()
    if not (args.repro or args.cmin):ap.error('specify --repro and/or --cmin')
    if args.repro:prepare_ap(args.repro.resolve())
    if args.cmin:prepare_cm(args.cmin,[US,CN])
