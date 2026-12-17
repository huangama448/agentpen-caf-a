from pathlib import Path
import os, csv, hashlib, json, pandas as pd
home=Path(__file__).resolve().parent
s2=home.parent/'stage2/AgentPEN-US'
inputs=Path(os.environ.get('AP_INPUTS',home/'code/artifacts/AP_US'))
inputs.mkdir(parents=True,exist_ok=True)
root=Path(os.environ['REPRO'])/'upstream'
companies={r['Symbol'].strip('$ '):r['Company'].strip() for r in csv.DictReader(open(root/'stocknet-dataset/StockTable'),delimiter='\t') if r.get('Symbol')}
cols=['hid','ticker','source_file_date','date','created_at','text']
allrows=pd.concat([pd.read_parquet(s2/f,columns=cols) for f in ['headlines.parquet','excluded_future.parquet']],ignore_index=True)
allrows=allrows.rename(columns={'date':'published_utc','source_file_date':'date'})
allrows['line']=allrows.hid.str.rsplit('_',n=1).str[-1].astype(int)
allrows=allrows.sort_values(['ticker','date','line'],ignore_index=True)
allrows['company']=allrows.ticker.map(companies)
allrows['split']=pd.cut(pd.to_datetime(allrows.date),pd.to_datetime(['2014-01-01','2015-08-01','2015-10-01','2016-01-01','2016-01-02']),labels=['train','dev','test','outside'],right=False).astype(str)
allrows['misdated_future']=allrows.published_utc>allrows.date
allrows['title_id']=allrows.hid
assert len(allrows)==allrows.hid.nunique()==213588 and allrows.misdated_future.sum()==88600
assert not allrows.company.isna().any() and allrows.text.str.strip().ne('').all()
assert allrows.groupby(['ticker','date']).size().shape[0]==32934
assert allrows.hid.str.match('AP_[^_]+_[0-9-]+_[0-9]+').all()
a=allrows[['hid','ticker','date','text','split','company']]
a.to_parquet(inputs/'headlines.parquet',index=False,compression='zstd')
a.to_parquet(home/'headlines.parquet',index=False,compression='zstd')
allrows[['hid','ticker','date','line','created_at','published_utc','misdated_future','split']].to_parquet(home/'alignment.parquet',index=False,compression='zstd')
meta={'rows':len(a),'stocks':int(a.ticker.nunique()),'unique_prompts':int(len(a.drop_duplicates(['ticker','date','text','company']))),'split':{s:int(n) for s,n in a.split.value_counts().items()},'future':int(allrows.misdated_future.sum()),'source_sha256':hashlib.sha256((home/'headlines.parquet').read_bytes()).hexdigest()}
print(meta)
(home/'inputs.json').write_text(json.dumps(meta,indent=2))
