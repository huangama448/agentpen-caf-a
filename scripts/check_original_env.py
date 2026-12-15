"""Run on B's original server. Rebuild frozen D models and verify original predictions."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import ast,sys,json,hashlib,platform,zipfile
from pathlib import Path
import numpy as np,pandas as pd,torch,sklearn
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
ROOT=Path('/root/autodl-tmp')
A=ROOT/'A_probe_ext'; F=ROOT/'for_A'; O=A/'results/probe_ext'
OUT=A/'original_env_check';OUT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2))
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
# Load the original architecture and training loop without executing experiments.
tree=ast.parse((A/'scripts/probe_ext.py').read_text())
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('network','epoch','predict')]
assert len(nodes)==3
ns=dict(torch=torch,nn=nn,BATCH=256)
exec(compile(ast.Module(body=nodes,type_ignores=[]),'original_training','exec'),ns)
meta=dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(A/'scripts/probe_ext.py'),markets={})
for m in ('US','CN'):
    lab=pd.read_parquet(F/f'{m}_labels.parquet').reset_index(drop=True)
    mat=np.load(F/f'{m}_hidden_L27.npy',mmap_mode='r')
    manifest=read(F/'MANIFEST.json')
    for name in (f'{m}_labels.parquet',f'{m}_hidden_L27.npy'):
        assert sha(F/name)==manifest[name]['sha256']
    idx=lab.reset_index().set_index('hid')['index']
    cfg=read(O/f'preds/{m}_D_L27.json')
    old=pd.read_csv(O/f'preds/{m}_D_L27_on_{m}.csv',float_precision='round_trip')
    ref=pd.read_csv(O/f'preds/{m}_flip_L27_on_{m}.csv',float_precision='round_trip')
    train=lab.set_index('hid').loc[cfg['train_ids']]
    med,op,*_=read(O/'probe_ext.json')['rules'][m]['D'];assert op=='>'
    v=train.D.copy();v[(v-med).abs()<=1e-6]=med
    y=(v>med).astype(int).to_numpy()
    assert np.isfinite(train.D).all() and set(train.index).isdisjoint(ref.hid)
    x=np.array(mat[idx.loc[train.index]],dtype=np.float32)
    test=np.array(mat[idx.loc[ref.hid]],dtype=np.float32)
    est=make_pipeline(StandardScaler(),LogisticRegression(C=cfg['C'],max_iter=2000))
    est.fit(x,y)
    full=ref[['hid']].copy();full['lr']=est.predict_proba(test)[:,1]
    sc=StandardScaler()
    for chunk in np.array_split(x,max(1,len(x)//512)):sc.partial_fit(chunk)
    xt=torch.from_numpy(sc.transform(x,copy=False));yt=torch.tensor(y,dtype=torch.float32)
    xv=torch.from_numpy(sc.transform(test,copy=False))
    for seed in cfg['seeds']:
        state=ns['network'](seed,cfg['wd'])
        for _ in range(cfg['epochs']):ns['epoch'](state,xt,yt)
        full[f'mlp{seed}']=ns['predict'](state,xv)
    known=full.set_index('hid').loc[old.hid]
    delta={k:float(abs(known[k].to_numpy()-old[k].to_numpy()).max()) for k in ['lr','mlp0','mlp1','mlp2']}
    meta['markets'][m]=dict(max_abs=delta,pass_check=max(delta.values())<1e-5)
    print(m,meta['markets'][m],flush=True)
    # Save the diagnostic even if this environment still differs.
    full.to_csv(OUT/f'rebuilt_D_{m}.csv',index=False)
    save(OUT/'environment_check.json',meta)
    if max(delta.values())>=1e-5:raise RuntimeError('Original predictions differ; inspect metadata before delivery')
    for method,s in [('lr_L27',full.lr),('mlp_L27',full[['mlp0','mlp1','mlp2']].mean(axis=1))]:
        full[['hid']].assign(score=s).to_parquet(OUT/f'{method}_D_{m}.parquet',index=False)
with zipfile.ZipFile(A/'A_original_env_verified.zip','w',zipfile.ZIP_DEFLATED) as z:
    files=[f for f in OUT.iterdir() if f.is_file()]
    for f in files:z.write(f,f.name)
    z.writestr('SHA256SUMS.txt',''.join(sha(f)+'  '+f.name+'\n' for f in files))
print('VERIFIED',A/'A_original_env_verified.zip',flush=True)
