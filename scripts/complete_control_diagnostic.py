import os,sys,time,json
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parent))
import probe_ablation as b
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
b.F=b.ROOT.parent/'for_A';b.P=b.ROOT.parent.parent
# Only parallelize independent CV folds; the grid, labels, split and tie order are fixed.
original_grid=b.GridSearchCV
def threaded_grid(*a,**kw):return original_grid(*a,**kw,n_jobs=3)
b.GridSearchCV=threaded_grid
rows=[]
for m in ('US','CN'):
 z,x=b.l27(m)
 for t in ('flip','D'):
  a,te,ids=b.data(m,t);v=x[z.index.get_indexer(ids)];truth=b.old(m,t)
  for rep in range(3):
   with joblib.parallel_backend('threading'),threadpool_limits(limits=1,user_api='blas'):
    f=b.run(m,t,v,'shuffle',rep).loc[truth.index]
   r=dict(market=m,target=t,seed=rep,n=len(truth),lr=float(b.auc(truth.y,f.lr)),mlp=float(b.auc(truth.y,f[f'mlp{rep}'])))
   r['alarm']=max(r['lr'],r['mlp'])>.55
   rows.append(r);b.save(b.CACHE/'S5_all_seeds_diagnostic.json',rows)
   print('CONTROL',r,flush=True)
print('DIAGNOSTIC COMPLETE; this is not an automatic control pass',flush=True)
