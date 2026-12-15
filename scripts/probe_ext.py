"""A's CPU probe extension. Run --experiment 0 first; then 1, 2, 3, 4 or all."""
import argparse, csv, hashlib, json, os, sys, time, subprocess, platform
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
if '--experiment' in sys.argv and sys.argv[sys.argv.index('--experiment')+1] in ('S1','S3','S5','A5','A6','A7','report'):
    from probe_ablation import main
    main()
    sys.exit(0)
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score as auc
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--input',type=Path,default=ROOT.parent/'for_A')
ap.add_argument('--project',type=Path,default=ROOT.parent/'CAF_project')
ap.add_argument('--output',type=Path,default=ROOT/'results/probe_ext')
ap.add_argument('--experiment',choices=['0','1','2','3','4','all'],required=True)
ap.add_argument('--worker',nargs=6,help=argparse.SUPPRESS)
a=ap.parse_args()
F,P,O=a.input.resolve(),a.project.resolve(),a.output.resolve()
sys.path.insert(0,str(P))
from complexity import probe as B
assert Path(B.__file__).resolve()==P/'complexity/probe.py'
O.mkdir(parents=True,exist_ok=True)
D=O/'preds'
D.mkdir(exist_ok=True)
markets=('US','CN')
levels=(18,27,34)
targets=('D','flip','SE_P','SE_Q')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item()))
    tmp.replace(p)
def check(b,msg):
    if not b: raise ValueError(msg)
def read(p):return json.loads(p.read_text())
def X(m,l):return np.load(F/f'{m}_hidden_L{l}.npy',mmap_mode='r',allow_pickle=False)
def llm(m):return P/'artifacts'/m/'llm'/'main'
def labels(m):return pd.read_parquet(F/f'{m}_labels.parquet')
def rule(m,t):
    with (P/'results'/f'probe_auroc_{m}.csv').open() as f:
        r,=[r for r in csv.DictReader(f) if r['target']==t and r['selected'].lower()=='true']
    return float(r['median']),r['op'],int(r['layer']),float(r['C'])
def dataset(m,t):
    df=labels(m)
    if t=='flip':
        p,q=[df[[v+'_'+k for k in ('up','down','unc')]].to_numpy(float) for v in ('P','Q')]
        ok=np.logical_and.reduce([np.isfinite(x).all(1)&(x>=0).all(1)&np.isclose(x.sum(1),1,atol=1e-5) for x in (p,q)])
        y=(p.argmax(1)!=q.argmax(1)).astype(int)
    else:
        med,op,_,_=rule(m,t)
        v=df[t].astype(float).copy()
        ok=np.isfinite(v.to_numpy())
        if t=='D':v[(v-med).abs()<=1e-6]=med
        y=B.apply_rule(v,med,op)
    df['y']=y
    return df.loc[ok].copy()
def grid(x,y):
    g=B._grid().set_params(n_jobs=1).fit(x,y)
    return g.best_estimator_,float(g.best_params_['logisticregression__C'])
def align(m):
    df=labels(m); d=llm(m)
    check(df.hid.is_unique and not df.hid.isna().any() and len(df)==10300,m+' IDs')
    idx=pd.read_parquet(d/'hidden_index.parquet').set_index('hid').loc[df.hid,'row'].to_numpy()
    check(np.array_equal(idx,df.hidden_row),m+' row index')
    for tag,n1,n2 in [('main',2000,300),('ext',6000,2000)]:
        u=df[df.tag==tag]; v=pd.read_parquet(d.parent/tag/'labels.parquet')
        check(u.hid.tolist()==v.hid.tolist() and u.split.value_counts().to_dict()=={'train':n1,'val':n2},m+tag)
        for k in ('D','SE_P','SE_Q'):
            check(np.allclose(u[k],v[k],equal_nan=True),m+tag+k)
    for l in levels:
        mat=X(m,l); raw=np.load(d/f'hidden_L{l}.npy',mmap_mode='r')
        check(mat.shape==(10300,2560) and np.isfinite(mat).all(),m+str(l))
        for j in range(0,len(idx),512):
            check(np.array_equal(mat[j:j+512],raw[idx[j:j+512]]),m+str(l)+' row content')
        print('aligned',m,l,flush=True)
    return {t:dataset(m,t).groupby(['tag','split']).size().unstack().to_dict() for t in targets}
def gate():
    data=read(F/'MANIFEST.json')
    for m in markets:
        for name in [m+'_labels.parquet']+[f'{m}_hidden_L{l}.npy' for l in levels]:
            check(sha(F/name)==data[name]['sha256'],name)
    report={'alignment':{m:align(m) for m in markets},'reproduction':{},'manifest':sha(F/'MANIFEST.json'),'probe':sha(P/'complexity/probe.py'),'sklearn':sklearn.__version__,'python':platform.python_version(),'pass':False}
    for m,ref in zip(markets,[.921,.882]):
        z=dataset(m,'D').query('tag=="main"'); tr=z[z.split=='train']; va=z[z.split=='val']
        h=X(m,27);est,c=grid(h[tr.index].astype('f'),tr.y.to_numpy())
        score=est.predict_proba(h[va.index].astype('f'))[:,1]
        value=float(auc(va.y,score))
        va[['hid','split','y']].assign(lr=score).to_csv(D/f'gate_{m}.csv',index=False)
        report['reproduction'][m]=dict(auroc=value,C=c,expected=ref,train=len(tr),val=len(va),delta=value-ref)
        print(m,report['reproduction'][m],flush=True);save(O/'gate.json',report)
        check(abs(value-ref)<=.01,m+' reproduction failed; stop')
    report['pass']=True;save(O/'gate.json',report)
    print('GATE PASSED',flush=True)
if a.experiment=='0':
    gate();sys.exit(0)
g=read(O/'gate.json')
check(g['pass'] and g['manifest']==sha(F/'MANIFEST.json') and g['probe']==sha(P/'complexity/probe.py'),'Step 0 required')

import itertools
from functools import lru_cache
@lru_cache(None)
def shared(m):
    z=labels(m)
    cols=['hid','p0_up','p0_down','p0_unc']+list(B.TARGETS.values())
    c=pd.read_parquet(P/'artifacts'/m/'complexity.parquet',columns=cols).set_index('hid').loc[z.hid].reset_index()
    check(c.hid.tolist()==z.hid.tolist(),m+' score join')
    p=c[['p0_up','p0_down','p0_unc']].to_numpy(float)
    check(np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5),m+' P0')
    c['confidence']=1-p.max(1)
    return c

def boot(y,scores):
    # Reuse the same resampled rows for every score, including all MLP seeds.
    y=np.asarray(y,dtype=int);n=len(y);rng=np.random.default_rng(0)
    check(set(y)=={0,1},'single class')
    order=[np.unique(s,return_inverse=True)[1] for s in scores]
    def calc(w,idx):
        neg=np.bincount(idx,weights=w*(1-y));pos=np.bincount(idx,weights=w*y)
        return pos@(neg.cumsum()-.5*neg)/(pos.sum()*neg.sum())
    vals=np.array([auc(y,s) for s in scores])
    check(np.allclose(vals,[calc(np.ones(n),i) for i in order],atol=1e-12,rtol=0),'rank calculation')
    samples=[]
    while len(samples)<2000:
        w=np.bincount(rng.integers(n,size=n),minlength=n)
        if 0<w@y<n:samples.append([calc(w,i) for i in order])
    return vals,np.array(samples).T

def diff(v,b,i,j):
    delta=float(np.mean(v[i])-np.mean(v[j]))
    x=np.atleast_2d(b[i]).mean(0)-np.atleast_2d(b[j]).mean(0)
    lo,hi=np.quantile(x,[.025,.975])
    return dict(delta=delta,lo=lo,hi=hi,conclusion='没有显著差异' if lo<=0<=hi else ('显著提高' if lo>0 else '显著降低'))

def fmt(r):return '{delta:+.4f} [{lo:+.4f}, {hi:+.4f}] {conclusion}'.format(**r)
def table(name,head,rows):
    s=[' | '.join(head),' | '.join(['---']*len(head))]+[' | '.join(map(str,row)) for row in rows]
    (O/name).write_text('\n'.join('| '+line+' |' for line in s)+'\n')
def update(key,rows):
    f=O/'probe_ext.json'
    data=read(f) if f.exists() else {'gate':g,'bootstrap':{'pairs':2000,'seed':0,'CI':.95},'rules':{m:{t:rule(m,t) for t in targets if t!='flip'} for m in markets},'period':'ext includes 6000 training-period and 2000 validation-period titles per market. main validation subset overlaps in time.'}
    data[key]=rows;save(f,data)
def retest():
    rows=[];lines=[]
    for m in markets:
        for t in targets:
            z=dataset(m,t).query('tag=="ext"')
            c=shared(m).loc[z.index]; key='D' if t=='flip' else t
            pred=c[B.TARGETS[key]].to_numpy(float);base=c.confidence.to_numpy()
            check(np.isfinite(pred).all(),'missing B scores')
            z[['hid','split','y']].assign(probe=pred,confidence=base).to_csv(D/f'retest_{m}_{t}.csv',index=False)
            v,b=boot(z.y,[pred,base]);r=diff(v,b,0,1)
            old=pd.read_csv(P/'results'/f'probe_auroc_{m}.csv').query('selected').set_index('target')
            before=float(old.loc[key,'auroc_val']) if t!='flip' else None
            rows.append(dict(market=m,target=t,n=len(z),excluded=8000-len(z),positive=int(z.y.sum()),old=before,probe=v[0],confidence=v[1],comparison=r))
            lines.append([m,t,len(z),8000-len(z),f'{before:.4f}' if before else '—',f'{v[0]:.4f}',f'{v[1]:.4f}',fmt(r)])
            print(*lines[-1],flush=True)
    update('retest',rows)
    table('table_retest.md',['市场','目标','有效','排除','原验证 AUROC','新集探针','置信度','差值和 95% 区间'],lines)
if not a.worker and a.experiment in ('1','all'):retest()

# Training-only selection, single CPU worker. Resumption caches completed trials and predictions.
import gc, resource
def report(*args):
    print(time.strftime('%T'),*args,'peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,flush=True)
if a.worker and a.worker[0]=='mlp':
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
WDS=[1e-4,1e-3,1e-2]
SEEDS=[0,1,2]
BATCH=256
CACHE=O/'cache';CACHE.mkdir(exist_ok=True)
def network(seed,wd):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(2560,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,1))
    return net,torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=wd),torch.Generator().manual_seed(seed)
def epoch(state,x,y):
    net,opt,gen=state;net.train()
    for i in torch.randperm(len(y),generator=gen).split(BATCH):
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.binary_cross_entropy_with_logits(net(x[i]).flatten(),y[i])
        loss.backward();opt.step()
def predict(state,x):
    with torch.no_grad():return state[0].eval()(x).flatten().sigmoid().numpy()
def tune(x,y,wd,key):
    path=CACHE/f'{key}_wd{wd}.json'
    if path.exists():return read(path)
    folds=[]
    for i,j in StratifiedKFold(5,shuffle=True,random_state=B.SEED).split(x,y):
        sc=StandardScaler()
        for chunk in np.array_split(i,max(1,len(i)//512)):
            sc.partial_fit(x[chunk])
        folds.append((i,j,sc,network(0,wd)))
    hist=[];best=-1.;stop=0
    for ep in range(1,201):
        oof=np.empty(len(y))
        for i,j,sc,state in folds:
            torch.manual_seed(ep)
            net,opt,gen=state;net.train()
            for k in torch.randperm(len(i),generator=gen).split(BATCH):
                index=i[k.numpy()]
                xt=torch.from_numpy(sc.transform(x[index],copy=False))
                yt=torch.tensor(y[index],dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                loss=nn.functional.binary_cross_entropy_with_logits(net(xt).flatten(),yt)
                loss.backward();opt.step()
            oof[j]=predict(state,torch.from_numpy(sc.transform(x[j],copy=False)))
        if ep==1 or ep%5==0: report(key,wd,'epoch',ep)
        val=float(auc(y,oof));hist.append(val)
        if val>best:best=val;stop=ep
        if ep-stop>=10:break
    info=dict(wd=wd,epochs=stop,auroc=best,history=hist)
    save(path,info);print(key,wd,'best',stop,round(best,5),time.strftime('%H:%M:%S'),flush=True)
    return info

def fit(m,t,l,size=None,rep=None):
    key=f'{m}_{t}_L{l}'+('' if size is None else f'_n{size}_r{rep}')
    cfgpath=D/(key+'.json')
    if cfgpath.exists():return read(cfgpath)
    lrpath=CACHE/(key+'_lr.json')
    if not a.worker:
        for task in ('lr','mlp'):
            if task=='lr' and lrpath.exists():continue
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--input',str(F),'--project',str(P),'--output',str(O),'--experiment',a.experiment,'--worker',task,m,t,str(l),str(size or 0),str(rep or 0)],check=True)
        return read(cfgpath)
    z=dataset(m,t);tr=z[z.tag=='ext']
    if size is not None:tr=tr.iloc[np.random.default_rng(rep).permutation(len(tr))[:size]]
    x=X(m,l)[tr.index].astype(np.float32,copy=False);y=tr.y.to_numpy()
    tests={m:z[z.tag=='main']}
    if size is None and t in ('D','flip') and l==27:
        other='US' if m=='CN' else 'CN';tests[other]=dataset(other,t).query('tag=="main"')
    print('start',key,len(y),time.strftime('%H:%M:%S'),flush=True)
    if a.worker[0]=='lr':
        report(key,'LR start')
        est,c=grid(x,y)
        res=dict(C=c,ids=tr.hid.tolist(),scores={})
        for dest,te in tests.items():
            h=np.array(X(dest,l)[te.index],dtype=np.float32)
            res['scores'][dest]=dict(ids=te.hid.tolist(),lr=est.predict_proba(h)[:,1].tolist(),confidence=shared(dest).loc[te.index,'confidence'].tolist())
        save(lrpath,res);report(key,'LR complete',c);return
    res=read(lrpath);c=res['C'];check(tr.hid.tolist()==res['ids'],'LR training IDs')
    report(key,'MLP start')
    trials=[tune(x,y,wd,key) for wd in WDS];win=max(trials,key=lambda r:r['auroc'])
    seeds=SEEDS if rep is None else [rep]
    cfg=dict(key=key,market=m,target=t,layer=l,requested=size or 8000,actual=len(y),seeds=seeds,C=c,wd=win['wd'],epochs=win['epochs'],cv=trials,cv_seed=B.SEED,train_ids=tr.hid.tolist(),tests=list(tests))
    sc=StandardScaler()
    for chunk in np.array_split(x,max(1,len(x)//512)):sc.partial_fit(chunk)
    xt=torch.from_numpy(sc.transform(x,copy=False));yt=torch.tensor(y,dtype=torch.float32)
    nets=[]
    for seed in seeds:
        state=network(seed,win['wd'])
        for _ in range(win['epochs']):epoch(state,xt,yt)
        nets.append((state[0],None,None))
    for dest,te in tests.items():
        h=np.array(X(dest,l)[te.index],dtype=np.float32);v=torch.from_numpy(sc.transform(h,copy=False))
        out=te[['hid','split','y']].copy();pred=res['scores'][dest];check(pred['ids']==te.hid.tolist(),'LR test IDs')
        out['confidence']=pred['confidence'];out['lr']=pred['lr']
        for seed,net in zip(seeds,nets):out[f'mlp{seed}']=predict(net,v)
        out.to_csv(D/f'{key}_on_{dest}.csv',index=False)
    save(cfgpath,cfg);return cfg

if a.worker:
    task,m,t,l,n,r=a.worker
    fit(m,t,int(l),int(n) or None,int(r) if int(n) else None)
    sys.exit(0)

def loadpred(m,t,l,dest=None,suffix=''):
    return pd.read_csv(D/f'{m}_{t}_L{l}{suffix}_on_{dest or m}.csv',float_precision='round_trip')
def summarize(frame):
    v,b=boot(frame.y,[frame[k] for k in ('confidence','lr','mlp0','mlp1','mlp2')]);s=slice(2,5)
    return dict(n=len(frame),confidence=v[0],lr=v[1],mlp=v[s].mean(),sd=v[s].std(ddof=1),seeds=v[s].tolist(),mlp_lr=diff(v,b,s,1),lr_base=diff(v,b,1,0),mlp_base=diff(v,b,s,0))
def main_table():
    rows=[];lines=[]
    for t,l,m in itertools.product(targets,(27,18,34),markets):
        cfg=fit(m,t,l);f=loadpred(m,t,l)
        for subset,fr in [('main',f),('val',f[f.split=='val'])]:
            r=summarize(fr);rows.append(dict(market=m,target=t,layer=l,subset=subset,training=cfg['actual'],C=cfg['C'],wd=cfg['wd'],epochs=cfg['epochs'],**r))
            lines.append([m,t,l,subset,cfg['actual'],len(fr),f"{r['confidence']:.4f}",f"{r['lr']:.4f}",f"{r['mlp']:.4f} ± {r['sd']:.4f}",fmt(r['mlp_lr']),fmt(r['lr_base']),fmt(r['mlp_base'])])
        update('main',rows)
        table('table_main.md',['市场','目标','层','子集','训练','测试','置信度','LR','MLP 均值 ± SD','MLP−LR','LR−基线','MLP−基线'],lines)
        print('completed',cfg['key'],flush=True)
if a.experiment in ('2','all'):main_table()

def transfer():
    rows=[];lines=[]
    for t,m in itertools.product(('D','flip'),markets):
        src='CN' if m=='US' else 'US'
        home=loadpred(m,t,27);away=loadpred(src,t,27,m)
        check(home[['hid','y','split']].equals(away[['hid','y','split']]),'transfer pairing')
        for model,cols in [('LR',['lr']),('MLP',['mlp0','mlp1','mlp2'])]:
            v,b=boot(home.y,[df[k] for df in (away,home) for k in cols]);k=len(cols)
            delta=diff(v,b,slice(0,k),slice(k,2*k))
            rows.append(dict(source=src,destination=m,target=t,model=model,n=len(home),transfer=v[:k].mean(),local=v[k:].mean(),transfer_seeds=v[:k].tolist(),local_seeds=v[k:].tolist(),comparison=delta))
            lines.append([src+'→'+m,t,model,len(home),f'{v[:k].mean():.4f}',f'{v[k:].mean():.4f}',fmt(delta)])
    update('transfer',rows);table('table_transfer.md',['迁移','目标','模型','样本数','迁移','本市场','差值和 95% 区间'],lines)

def learning():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharey=True,layout='constrained');rows=[]
    for ax,(m,t) in zip(axes.flat,itertools.product(markets,('D','flip'))):
        full=loadpred(m,t,27);base=auc(full.y,full.confidence);panel=[]
        for n in (250,500,1000,2000,4000,8000):
            scores={'lr':[],'mlp':[]}
            if n==8000:
                cfg=read(D/f'{m}_{t}_L27.json')
                scores['lr']=[auc(full.y,full.lr)]
                scores['mlp']=[auc(full.y,full[f'mlp{i}']) for i in SEEDS]
            else:
                for rep in SEEDS:
                    cfg=fit(m,t,27,n,rep);f=loadpred(m,t,27,suffix=f'_n{n}_r{rep}')
                    check(full[['hid','y']].equals(f[['hid','y']]),'curve pairing')
                    scores['lr'].append(auc(f.y,f.lr));scores['mlp'].append(auc(f.y,f[f'mlp{rep}']))
            row=dict(market=m,target=t,requested=n,actual=cfg['actual'],test=len(full),confidence=base,scores=scores)
            for k,vals in scores.items():
                row[k]=float(np.mean(vals));row[k+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
            rows.append(row);panel.append(row);update('learning',rows)
        ax.set_xscale('log',base=2);ax.set_title(m+' / '+t+' · L27',loc='left',fontweight='bold')
        for k,color,marker in [('lr','#116879','o'),('mlp','#b34520','s')]:
            ax.errorbar([r['actual'] for r in panel],[r[k] for r in panel],yerr=[r[k+'_sd'] or 0 for r in panel],color=color,marker=marker,capsize=3,label=k.upper())
        ax.axhline(base,ls='--',color='#687382',label='Confidence');ax.grid(axis='y',alpha=.2)
        ax.set_xticks([r['actual'] for r in panel],labels=[str(r['actual']) for r in panel]);ax.set_ylabel('Old-set AUROC');ax.set_xlabel('Training labels (log scale)')
    axes[0,0].legend(frameon=False);fig.suptitle('Probe learning curves · mean ± 1 SD',fontsize=15)
    fig.savefig(O/'learning_curve.png',dpi=200);plt.close(fig)
if a.experiment in ('3','all'):transfer()
if a.experiment in ('4','all'):learning()

