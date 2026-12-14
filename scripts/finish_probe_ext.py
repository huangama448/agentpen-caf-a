"""Server-only queue and offline export. Use after step 1 in the dedicated A_probe_ext checkout."""
import argparse, csv, hashlib, json, os, subprocess as sp, sys, time, zipfile, traceback, fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'results/probe_ext';D=O/'preds';S=ROOT/'scripts/probe_ext.py'

def git(*args):
    return sp.check_output(['git','-C',str(ROOT),*map(str,args)],text=True).strip()
def read(p):return json.loads(p.read_text())
def require(ok,s):
    if not ok: raise RuntimeError(s)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def status(stage,detail=''):
    cfg=[f.stem for f in D.glob('*.json')]
    info=dict(time=time.strftime('%Y-%m-%d %H:%M:%S %z'),stage=stage,main=sum('_n' not in x for x in cfg),main_total=24,curve=sum('_n' in x for x in cfg),curve_total=60,detail=detail)
    q=ROOT/'progress.tmp';q.write_text(json.dumps(info,indent=2,ensure_ascii=False));q.replace(ROOT/'progress.json')
def inputs():
    meta=read(O/'config.json')
    require(ROOT.name=='A_probe_ext' and git('branch','--show-current')=='a/probe-ext','wrong working directory')
    require(git('rev-list','--max-parents=0','HEAD')==meta['prereg'],'history')
    for name,value in meta['sha256'].items():require(digest(ROOT.parent/name)==value,name)
    require(read(O/'gate.json')['pass'],'gate')
    for name,v in read(ROOT.parent/'for_A/MANIFEST.json').items():
        if isinstance(v,dict) and 'sha256' in v:
            require(Path(name).name==name and digest(ROOT.parent/'for_A'/name)==v['sha256'],name)
def validate(stage):
    r=read(O/'probe_ext.json')
    for k,n in [('retest',8),('main',48),('transfer',8),('learning',24)][:stage]:
        require(len(r.get(k,[]))==n,k+' incomplete')
        if k!='learning':require(len((O/('table_'+k+'.md')).read_text().splitlines())==n+2,k+' table')
    if stage<4:return
    require((O/'learning_curve.png').read_bytes()[:8]==bytes.fromhex('89504e470d0a1a0a'),'image')
    require(len(list(D.glob('*.json')))==84 and len(list(D.glob('*.csv')))==98,'prediction count')
    for p in D.glob('*.json'):
        c=read(p);ids={str(x) for x in c['train_ids']}
        require(len(ids)==c['actual'] and len(c['cv'])==3 and c['C'] in (.01,.1,1.),p.name)
        for dest in c['tests']:
            fn=D/(p.stem+'_on_'+dest+'.csv')
            with fn.open() as f:rows=list(csv.DictReader(f))
            keys={x['hid'] for x in rows};labels={x['y'] for x in rows}
            require(len(keys)==len(rows) and labels=={'0','1'},fn.name)
            if dest==c['market']:require(not ids.intersection(keys),'overlap '+fn.name)
            cols=['lr','confidence']+['mlp'+str(i) for i in c['seeds']]
            require(all(0<=float(x[col])<=1 for x in rows for col in cols),fn.name)
    for x in r['main']:
        require(len(x['seeds'])==3 and x['subset'] in ('main','val'),'seeds')
        for col in ('mlp_lr','lr_base','mlp_base'):
            v=x[col];require((v['lo']<=0<=v['hi'])==(v['conclusion']=='没有显著差异'),'CI')

def summary():
    r=read(O/'probe_ext.json');lines=['# A 探针实验汇总','','以下为标题级配对自助法 95% 区间，未作多重校正。实验 2 主比较只计旧集全体。原验证期子集另见主表。','']
    def counts(title,items):
        pos=sum(x['lo']>0 for x in items);neg=sum(x['hi']<0 for x in items)
        lines.append(f'- {title}共 {len(items)} 项，显著提高 {pos} 项，显著降低 {neg} 项，没有显著差异 {len(items)-pos-neg} 项。')
    counts('独立复验探针对比置信度',[x['comparison'] for x in r['retest']])
    for key,name in [('mlp_lr','MLP 对比 LR'),('lr_base','LR 对比置信度'),('mlp_base','MLP 对比置信度')]:
        counts(name,[x[key] for x in r['main'] if x['subset']=='main'])
    counts('跨市场对比本市场',[x['comparison'] for x in r['transfer']])
    lines.extend(['','## 学习曲线的实际样本量和平均 AUROC','','| 市场 | 目标 | 训练数 | LR | MLP | 置信度 |','|---|---|---|---|---|---|'])
    for x in r['learning']:lines.append('| {market} | {target} | {actual} | {lr:.4f} | {mlp:.4f} | {confidence:.4f} |'.format(**x))
    lines+=['','完整差值及区间见三个表。上述显著项数仅作索引，各项使用重叠样本，不构成独立投票。']
    (O/'summary.md').write_text('\n'.join(lines)+'\n')

def package(final=False):
    label='final' if final else 'checkpoint'
    bundle=ROOT/('a_probe_ext_'+label+'.bundle')
    git('bundle','create',bundle,'a/probe-ext');git('bundle','verify',bundle)
    files=[ROOT/f for f in git('ls-files').splitlines()]+[bundle]
    if not final:
        files += [O/n for n in ('gate.json','table_retest.md','config.json')]+list(D.glob('gate_*.csv'))+list(D.glob('retest_*.csv'))
    files=sorted(set(files));require(all(p.is_file() for p in files),'missing tracked file')
    path=ROOT/f'A_probe_ext_{label}.zip';tmp=path.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in files:z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr('SHA256SUMS.txt',''.join(digest(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in files))
    with zipfile.ZipFile(tmp) as z:require(z.testzip() is None,'zip CRC')
    tmp.replace(path);value=digest(path)
    path.with_suffix('.zip.sha256').write_text(value+'  '+path.name+'\n');print(path,value,flush=True)

def wait_for(pid):
    while True:
        try:state=Path(f'/proc/{pid}/stat').read_text().split()[2]
        except FileNotFoundError:break
        if state in ('Z','X'):break
        status('experiment 2',str(pid));time.sleep(20)
    validate(2)

def run(n):
    with (ROOT/f'run_{n}_queue.log').open('a') as f:
        job=sp.Popen([sys.executable,'-u',str(S),'--experiment',str(n)],cwd=ROOT,stdout=f,stderr=sp.STDOUT)
        while job.poll() is None:
            status(f'experiment {n}',str(job.pid))
            try:job.wait(timeout=20)
            except sp.TimeoutExpired:pass
        require(job.returncode==0,f'error in run_{n}_queue.log')
    validate(n)

def finish():
    inputs();validate(4);summary()
    names=['gate.json','config.json','probe_ext.json','table_retest.md','table_main.md','table_transfer.md','summary.md','learning_curve.png']
    paths=[O/n for n in names]+list(D.glob('*.json'))+list(D.glob('*.csv'))
    require(not git('diff','--cached','--name-only'),'unexpected staged paths')
    git('add','--',*[f.relative_to(ROOT) for f in paths])
    if git('diff','--cached','--name-only'):
        git('-c','user.name=Member A','-c','user.email=member-a@localhost','commit','-m','A: archive paired probe results, prediction scores and learning curves')
    package(True);status('complete',git('rev-parse','HEAD'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--wait-pid',type=int);mode.add_argument('--checkpoint',action='store_true');mode.add_argument('--resume',type=int,choices=[2,3,4,5])
    a=ap.parse_args()
    with (ROOT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            inputs();validate(1)
            if a.checkpoint:package();sys.exit(0)
            if a.wait_pid:wait_for(a.wait_pid)
            for i in range(a.resume or 3,5):
                validate(i-1);run(i)
            finish()
        except Exception as e:
            status('stopped',str(e));raise
