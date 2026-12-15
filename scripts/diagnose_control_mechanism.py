import os,sys,json
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import probe_ablation as b
import numpy as np
from sklearn.preprocessing import StandardScaler
b.torch.set_num_threads(3)
b.F=b.ROOT.parent/'for_A';b.P=b.ROOT.parent.parent
z,x=b.l27('US');a,t,ids=b.data('US','flip');v=x[z.index.get_indexer(ids)];xt,xv=np.split(v,[len(a)])
sc=StandardScaler().fit(xt);b.dim=2560
tr=b.torch.from_numpy(sc.transform(xt));te=b.torch.from_numpy(sc.transform(xv));rate=float(a.y.mean());out=[]
for seed in range(3):
 for condition in ['init','shuffled','constant_prior','constant_half']:
  net=b.network(seed,.0001)
  y=np.random.default_rng(seed).permutation(a.y.to_numpy()).astype('f') if condition=='shuffled' else np.full(len(a),rate if condition=='constant_prior' else .5,dtype='f')
  for _ in range(0 if condition=='init' else 2):b.epoch(net,tr,b.torch.tensor(y))
  score=b.predict(net,te)
  f=b.pd.DataFrame(dict(hid=t.index,score=score));f.to_csv(b.CACHE/f'control_mechanism_{condition}_{seed}.csv',index=False)
  r=dict(seed=seed,condition=condition,epochs=0 if condition=='init' else 2,auroc=float(b.auc(t.y,score)))
  print(r,flush=True);out.append(r)
b.save(b.CACHE/'control_mechanism.json',out)
