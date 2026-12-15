"""Verify A's ablation handoff without fitting any models."""
from pathlib import Path
import hashlib,json,zipfile
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score as auc
R=Path(__file__).resolve().parents[1];O=R/'results/probe_ext';D=O/'preds';C=O/'ablation'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate(final=False):
 stats=[];allpaths=[]
 for m in ['US','CN']:
  ref=pd.read_csv(D/f'{m}_flip_L27_on_{m}.csv').hid
  train=pd.read_parquet(R.parent/'for_A'/f'{m}_labels.parquet').query("tag=='ext'").hid
  assert set(ref).isdisjoint(train)
  for t in ['D','flip']:
   truth=pd.read_csv(D/f'{m}_{t}_L27_on_{m}.csv',float_precision='round_trip').set_index('hid')
   for name in ['lr_L27','mlp_L27','surface','gte']:
    p=D/f'{name}_{t}_{m}.parquet';f=pd.read_parquet(p)
    assert list(f)==['hid','score'] and f.hid.equals(ref) and f.hid.is_unique and len(f)==2300
    assert f.score.between(0,1).all() and np.isfinite(f.score).all()
    v=f.set_index('hid').loc[truth.index,'score']
    stats.append(dict(market=m,target=t,method=name,rows=2300,eval_n=len(truth),auroc_of_export=float(auc(truth.y,v)),sha256=digest(p)))
    allpaths.append(p)
 controls=read(C/'S5_all_seeds_diagnostic.json') if (C/'S5_all_seeds_diagnostic.json').exists() else []
 if final:
  assert len(controls)==12 and len({(x['market'],x['target'],x['seed']) for x in controls})==12
  assert not '待完成' in (O/'table_baselines.md').read_text(encoding='utf8')
  for m in ['US','CN']:
   for t in ['D','flip']:
    for seed in range(3):
     f=pd.read_csv(C/f'shuffle_{m}_{t}_{seed}.csv').set_index('hid')
     truth=pd.read_csv(D/f'{m}_{t}_L27_on_{m}.csv').set_index('hid')
     rec=next(x for x in controls if (x['market'],x['target'],x['seed'])==(m,t,seed))
     for key,col in [('lr','lr'),('mlp','mlp'+str(seed))]:assert abs(auc(truth.y,f.loc[truth.index,col])-rec[key])<1e-10
 meta=dict(status='complete_with_failed_S5_control' if final else 'U1_complete_S5_diagnostic_running',exports=stats,control_rows=len(controls),control_alarm=sum(x['alarm'] for x in controls))
 (O/'handoff_validation.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
 files=allpaths+[O/'U1_readme.md',O/'original_env_check/environment_check.json']
 out=R.parent/'A_U1_scores.zip'
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(R).as_posix())
  z.writestr('SHA256SUMS.txt',''.join(digest(p)+'  '+p.relative_to(R).as_posix()+'\n' for p in files))
 with zipfile.ZipFile(out) as z:assert z.testzip() is None
 out.with_suffix('.zip.sha256').write_text(digest(out)+'  '+out.name+'\n')
 return meta
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');a=ap.parse_args()
 m=validate(a.final);print(m['status'],'exports',len(m['exports']),'S5 rows',m['control_rows'],'alarms',m['control_alarm'])
