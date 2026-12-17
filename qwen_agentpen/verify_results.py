"""Verify the AutoDL package, reconstruct scores from raw outputs, then attach scores to diagnostic samples."""
from pathlib import Path
import hashlib,json,tarfile,sys,re,math
import pandas as pd
import numpy as np

home=Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def verify(archive,checksum):
    if sha(archive)!=checksum: raise ValueError('Archive hash mismatch')
    dest=home/'server'
    dest.mkdir(exist_ok=True)
    names={'complexity/AP_US_relevance.parquet','artifacts/AP_US/llm/main/relevance_raw.jsonl','scoring_start.txt','scoring_end.txt','validation.json'}
    with tarfile.open(archive) as f:
        assert names<=set(f.getnames())
        for m in f:
            if m.isdir():continue
            assert m.isfile() and (m.name in names or re.fullmatch(r'logs/cost/main/AP_US_relevance_[0-9_]+\.json',m.name))
            p=dest/m.name
            p.parent.mkdir(parents=True,exist_ok=True)
            with f.extractfile(m) as stream,p.open('wb') as out:
                while chunk:=stream.read(1024*1024):out.write(chunk)
    validation=json.loads((dest/'validation.json').read_text())
    data=home/'headlines.parquet'
    out=dest/'complexity/AP_US_relevance.parquet'
    assert validation['input_sha256']==sha(data)==json.loads((home/'inputs.json').read_text())['source_sha256']
    assert validation['output_sha256']==sha(out)
    h=pd.read_parquet(data)
    s=pd.read_parquet(out)
    assert s.hid.is_unique and s.hid.equals(h.hid) and len(s)==213588
    assert s.relevance.between(0,10).all() and s.parse_ok.isin([0,1]).all() and s.parse_ok.sum()==validation['ok']
    print('VERIFIED',len(s),'parsed',int(s.parse_ok.sum()),flush=True)
    if '--quick' in sys.argv: return
    sys.path.insert(0,str(home/'code'))
    from llm.prompts import parse_relevance
    raw=dest/'artifacts/AP_US/llm/main/relevance_raw.jsonl'
    answers={}
    stop={}
    clean_json={}
    with raw.open() as f:
        for line in f:
            x=json.loads(line)
            assert x['hid'] not in answers
            response=x['text2'] if x['retry'] else x['text']
            p=parse_relevance(response)
            stop[x['hid']]=x['finish']
            try:
                clean_json[x['hid']]=isinstance(json.loads(response),dict)
            except (TypeError,ValueError):
                clean_json[x['hid']]=False
            answers[x['hid']]=(int(round(p['relevance'])) if p else 0, p['duration'] if p else float('nan'),p['affected'] if p else '',int(p is not None))
    assert len(answers)==len(s)
    for row in s.itertuples(index=False):
        rel,dur,aff,ok=answers[row.hid]
        assert rel==row.relevance and (dur==row.duration or (math.isnan(dur) and pd.isna(row.duration))) and aff==row.affected and ok==row.parse_ok
    a=pd.read_parquet(home/'alignment.parquet')
    assert a.hid.equals(h.hid)
    z=h.merge(a[['hid','line','created_at','published_utc','misdated_future']],on='hid',validate='1:1').merge(s,on='hid',validate='1:1')
    z['relevance_ge5']=z.relevance.ge(5)&z.parse_ok.eq(1)
    z['duration_valid']=z.duration.between(0,30)
    z['truncated']=z.hid.map(stop).eq('length')
    z['json_object_ok']=z.hid.map(clean_json)
    z['target_in_affected']=[t.upper() in {u.strip().lstrip('$').upper() for u in a.split(',')} for t,a in zip(z.ticker,z.affected)]
    z[z.truncated].to_csv(home/'truncated_21.csv',index=False,encoding='utf-8-sig')
    quality={'truncated':int(z.truncated.sum()),'not_standalone_json':int((~z.json_object_ok).sum()),'target_not_listed_exactly':int((~z.target_in_affected).sum())}
    assert quality['truncated']==validation['truncated_first_pass']
    assert int(z.relevance_ge5.sum())==validation['above_threshold'] and int(z.duration_valid.sum())==len(s)
    z.to_parquet(home/'AgentPEN-US_Qwen3-4B.parquet',index=False,compression='zstd')
    z.to_csv(home/'AgentPEN-US_Qwen3-4B.csv.gz',index=False,compression='gzip',encoding='utf-8-sig')
    groups=['split','misdated_future']
    def metrics(g):
        return {'headlines':len(g),'parsed':int(g.parse_ok.sum()),'relevant':int(g.relevance_ge5.sum()),'avg_score_parsed':round(float(g.loc[g.parse_ok.eq(1),'relevance'].mean()),4),'valid_duration':int(g.duration_valid.sum())}
    summary={'quality':quality,'archive':checksum,'full':metrics(z),'by_date_status':{str(t):metrics(g) for t,g in z.groupby('misdated_future')},'by_file_period':{t:metrics(g) for t,g in z.groupby('split')}}
    w=pd.read_parquet(home/'window_titles.parquet').merge(z[['hid','relevance','relevance_ge5','parse_ok','misdated_future']],on='hid',how='left',validate='m:1')
    keys=pd.read_csv(home/'sample_keys.csv')
    assert len(keys)==6632 and w.relevance.notna().all()
    for name,subset in [('all',w),('first30',w[w.in_first_30])]:
        b=subset.groupby(['sample_index','trading_bin']).relevance_ge5.sum()
        tab=subset.groupby('sample_index').agg(titles=('hid','size'),parsed=('parse_ok','sum'),relevant=('relevance_ge5','sum'),future=('misdated_future','sum'),mean_relevance=('relevance','mean'),max_relevance=('relevance','max'))
        tab['bins']=b.groupby(level=0).size()
        tab['min_relevant_per_bin']=b.groupby(level=0).min()
        keys=keys.merge(tab.add_prefix(name+'_'),on='sample_index',validate='1:1',how='left')
        summary[name]={'distinct':metrics(z[z.hid.isin(subset.hid)]),'per_split':{t:{'samples':len(g),'with_relevant':int(g[name+'_relevant'].gt(0).sum()),'all_bins_have_relevant':int(g[name+'_min_relevant_per_bin'].gt(0).sum()),'with_future':int(g[name+'_future'].gt(0).sum())} for t,g in keys.groupby('split')}}
    assert len(keys)==6632 and keys.all_titles.notna().all()
    keys.to_csv(home/'sample_coverage.csv',index=False)
    (home/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
