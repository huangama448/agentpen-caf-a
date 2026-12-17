import hashlib,json
from pathlib import Path
from importlib.metadata import version
import pandas as pd
src = Path('artifacts/AP_US/headlines.parquet')
out = Path('complexity/AP_US_relevance.parquet')
df=pd.read_parquet(src)
s=pd.read_parquet(out)
assert len(s)==len(df)==213588 and df.hid.is_unique and df.hid.equals(s.hid)
assert s.relevance.between(0,10).all() and s.parse_ok.isin([0,1]).all()
seen=set()
retry=cut=0
with open('artifacts/AP_US/llm/main/relevance_raw.jsonl') as f:
    for line in f:
        rec=json.loads(line)
        seen.add(rec['hid'])
        retry+=rec['retry']
        cut+=rec['finish']=='length'
assert seen==set(df.hid)
v={'versions':{p:version(p) for p in ('torch','transformers','vllm','pyarrow','pandas','modelscope')},
   'input_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'output_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
   'weights':{p.name:p.stat().st_size for p in sorted(Path('models/Qwen3-4B').glob('*.safetensors'))},
   'rows':len(s),'ok':int(s.parse_ok.sum()),'above_threshold':int(s.relevance.ge(5).sum()),'retried':retry,'truncated_first_pass':cut,
   'duration_missing':int(s.duration.isna().sum()),'duration_outside':int((s.duration.notna()&~s.duration.between(0,30)).sum()),
   'hist':{str(k):int(x) for k,x in s.relevance.value_counts().sort_index().items()}}
Path('validation.json').write_text(json.dumps(v,indent=2))
print('ROWS',len(s),'OK',v['ok'],'THRESHOLD',v['above_threshold'])
