"""Offline FILE ANALYSIS ONLY, no training, model loading or inference.

Run with Python -I -S. Network connections are rejected before optional local
Parquet imports. Torch/transformers and telemetry packages are never imported.
This does not retry the separately blocked training command.
"""
import builtins
import csv
import hashlib
import json
import math
import socket
import sys
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def deny_network(*args,**kwargs):raise RuntimeError('Network is forbidden in offline result analysis')
socket.socket.connect=deny_network
socket.socket.connect_ex=deny_network
socket.create_connection=deny_network
_import=builtins.__import__
def safe_import(name,*args,**kwargs):
    if name.split('.')[0] in {'torch','transformers','huggingface_hub','wandb','mlflow','langsmith','opentelemetry','sentry_sdk'}:
        raise RuntimeError(f'Training/telemetry import forbidden in file-only analysis: {name}')
    return _import(name,*args,**kwargs)
builtins.__import__=safe_import


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def metrics(tn,fp,fn,tp):
    n=tn+fp+fn+tp;d=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return dict(samples=n,tn=tn,fp=fp,fn=fn,tp=tp,acc=(tn+tp)/n,mcc=(tp*tn-fp*fn)/d if d else 0.,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,predicted_up_ratio=(fp+tp)/n)


def prediction_check(path,reference=None):
    counts=[0,0,0,0];seen={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            sid=r['sid'];assert sid not in seen
            y,p=int(r['y']),int(r['prediction']);assert y in (0,1) and p in (0,1)
            up,down=float(r['p_up']),float(r['p_down'])
            assert 0<=up<=1 and 0<=down<=1 and abs(up+down-1)<1e-5
            assert p==int(up>down)
            key=(r['ticker'],r['T'],y);seen[sid]=key
            if reference is not None:assert reference[sid]==key
            counts[2*y+p]+=1
    if reference is not None:assert seen.keys()==reference.keys()
    return metrics(*counts),seen


def main():
    c7=ROOT/'deliverables/incoming/C_stage2/unpacked/results/C7'
    c3=ROOT/'deliverables/incoming/C_stage3/unpacked_results'
    fixed=read(ROOT/'configs/a_execution_protocol.json')['config']
    fields=['learning_rate','auxiliary_daily_direction_weight','batch_size','epochs','patience','precision',
            'hidden_dim','lookback','num_heads','attention_dropout','classifier_dropout','selection_metric','weight_decay']
    refs={};out=[]
    # Ground truth for US is the previously independently audited A outputs.
    initial=read(ROOT/'configs/a_auxiliary_lr.json')
    selected=next(c for c in initial['candidates'] if c['learning_rate']==initial['learning_rate'])
    _,refs['US','val']=prediction_check(Path(selected['run'])/'val_predictions.csv')
    a_index=read(ROOT/'results/a_baseline_runs.json')
    a_b0=next(r for r in a_index if r['model']=='B0' and r['market']=='US' and r['seed']==0)
    _,refs['US','test']=prediction_check(Path(a_b0['run'])/'test_predictions.csv')
    for stage,root in [('C7',c7),('C3',c3)]:
        folders=sorted(root.glob('US/*/metrics.json'))+sorted(root.glob('CN/*/metrics.json'))
        for file in folders:
            folder=file.parent;result=read(file);cfg=read(folder/'config.json');meta=read(folder/'meta.json')
            assert not meta.get('synthetic_only')
            for k in fields:assert cfg[k]==fixed[k],(folder,k)
            market=cfg['market']
            if market=='CN':assert 'test' not in result['splits'] and not list(folder.glob('test_*'))
            expected_samples_hash=sha(ROOT/f'artifacts/{market}/samples.parquet')
            samples_hashes=[v for k,v in meta['data_sha256'].items() if k.replace('\\','/').endswith(f'{market}/samples.parquet')]
            assert samples_hashes==[expected_samples_hash]
            epochs=[json.loads(s) for s in (folder/'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
            best=max(epochs,key=lambda e:e['mcc']);assert best['epoch']==result['best_epoch']
            assert len(epochs)==result['epochs_run']
            observed={}
            for split,score in result['splits'].items():
                key=(market,split)
                if key not in refs:
                    _,refs[key]=prediction_check(folder/f'{split}_predictions.csv')
                m,_=prediction_check(folder/f'{split}_predictions.csv',refs[key])
                for k,v in m.items():assert abs(v-score[k])<1e-12,(folder,split,k)
                observed[split]=m
            out.append(dict(stage=stage,market=market,folder=folder.relative_to(ROOT).as_posix(),
                            experiment=folder.name.rsplit('_',1)[0],seed=cfg['seed'],
                            model=cfg['model'],evaluation=observed,config=cfg,
                            config_sha256=sha(folder/'config.json'),meta_sha256=sha(folder/'meta.json')))
    assert sum(r['stage']=='C7' for r in out)==6
    assert sum(r['stage']=='C3' for r in out)==42
    stats=read(ROOT/'logs/data_stats.json')
    assert len(refs['CN','val'])==28447 and sum(x[2] for x in refs['CN','val'].values())==13771
    summary=[]
    for stage in ['C7','C3']:
        for market in ['US','CN']:
            for exp in sorted({r['experiment'] for r in out if r['stage']==stage and r['market']==market}):
                group=[r for r in out if (r['stage'],r['market'],r['experiment'])==(stage,market,exp)]
                for split in sorted(set.intersection(*(set(r['evaluation']) for r in group))):
                    summary.append(dict(stage=stage,market=market,experiment=exp,split=split,n_seeds=len(group),
                                        **{k:sum(r['evaluation'][split][k] for r in group)/len(group)
                                           for k in ('acc','mcc','predicted_up_ratio')}))
    b0=[]
    for market in ['US','CN']:
        s=stats[market]['formal']['splits'];majority=int(s['train']['up']>s['train']['down'])
        for split in (['val','test'] if market=='US' else ['val']):
            d=s[split];m=metrics(0 if majority else d['down'],d['down'] if majority else 0,
                                0 if majority else d['up'],d['up'] if majority else 0)
            b0.append(dict(market=market,split=split,majority_class=majority,seed_invariant=True,
                           method='Exact deterministic calculation from previously verified formal label counts; not six stochastic training runs',**m))
    receipt=dict(c7_runs=6,c3_runs=42,all_prediction_metrics_recomputed=True,
                 cn_test_predictions_absent=True,configuration_matches=fields,
                 summaries=summary,runs=out,b0=b0,network='connections forbidden; file analysis only')
    write(ROOT/'logs/a_c_stage23_offline_audit.json',receipt)
    write(ROOT/'results/a_b0_exact_results.json',b0)
    print(json.dumps({'c7_runs':6,'c3_runs':42,'b0':b0,'summary':summary},ensure_ascii=False,indent=2),flush=True)
    # Read local Parquet tables solely to join real headlines/price windows to errors.
    sys.path.append('D:/app/anaconda/Lib/site-packages')
    import pyarrow.parquet as pq
    paths=[c3/f'US/B2_{s}/test_predictions.csv' for s in range(3)]
    predictions=[]
    for path in paths:
        with path.open(encoding='utf-8-sig',newline='') as f:predictions.append({r['sid']:r for r in csv.DictReader(f)})
    errors=[r for sid,r in predictions[0].items() if all(int(p[sid]['prediction'])!=int(r['y']) for p in predictions)]
    errors.sort(key=lambda r:(-max(float(r['p_up']),float(r['p_down'])),r['sid']))
    errors=errors[:12];wanted={r['sid'] for r in errors}
    samples={r['sid']:r for r in pq.read_table(ROOT/'artifacts/US/samples.parquet').to_pylist() if r['sid'] in wanted}
    hids={h for r in samples.values() for h,m in zip(r['hids'],r['mask']) if m}
    headlines={r['hid']:r for r in pq.read_table(ROOT/'artifacts/US/headlines.parquet').to_pylist() if r['hid'] in hids}
    complexity={r['hid']:r for r in pq.read_table(ROOT/'artifacts/US/complexity.parquet').to_pylist() if r['hid'] in hids}
    attention={}
    with (c3/'US/B2_0/test_attention.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line)
            if r['sid'] in wanted:attention[r['sid']]=r['attention']
    cases=[]
    for r in errors:
        sid=r['sid'];s=samples[sid];news=[]
        for slot,(h,m) in enumerate(zip(s['hids'],s['mask'])):
            if not m:continue
            row=headlines[h];c=complexity[h]
            news.append(dict(hid=h,date=row['date'],title=row['text'],attention=float(attention[sid][slot]),
                             **{k:c[k] for k in ('relevance','s_hat_P','s_hat_Q','d_hat')}))
        cases.append(dict(**r,three_seed_predictions=[int(p[sid]['prediction']) for p in predictions],
                          price_feat=s['price_feat'],news=news,analysis_status='real candidates; causal attribution pending case review'))
    write(ROOT/'logs/a_real_failure_candidates_20261214.json',cases)
    assert not any(n=='torch' or n.startswith('torch.') for n in sys.modules)
    print('Local Parquet joins completed; no training framework imported.',flush=True)


if __name__=='__main__':main()
