from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
from eval.metrics import binary_metrics, predictions_metrics, majority_vote, compare_predictions
from scripts.run_stocknet_experiments import plan
root=Path('results_stocknet_v1')
out=Path('C_analysis')
out.mkdir(exist_ok=True)
def read(f):return json.loads(Path(f).read_bytes())
jobs=plan('C')
assert jobs==read('logs/dry_C.json')['jobs'] and len(jobs)==15
assert read('logs/a_stocknet_independent_audit.json')['status']=='PASS'
models=['B2','CAF','B6','A6','A7']
runs={}
cohort=pd.read_parquet('artifacts_stocknet_v1/US/samples.parquet')
for job in jobs:
    seed=job['seed']
    label=job['experiment'][4:]
    assert job['market']=='US' and job['learning_rate']==1e-4 and job['auxiliary_daily_direction_weight']==.5 and job['selection_metric']=='mcc'
    assert job.get('shuffle_complexity',False)==(label=='A6') and ('rho0' in job['complexity_file'])==(label=='A7')
    paths=list(root.glob(f'*_US_SN8_{label}_s{seed}/metrics.json'))
    if not paths:continue
    assert len(paths)==1
    run=paths[0].parent
    cfg=read(run/'config.json')
    assert all(cfg[k]==v for k,v in job.items() if k!='device')
    meta=read(run/'meta.json')
    assert meta['device']=='cuda' and (run/'best.pt').stat().st_size>0
    for file,h in meta['source_sha256'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==h
    metrics=read(paths[0])
    history=[json.loads(s) for s in (run/'epochs.jsonl').read_text().splitlines()]
    best=metrics['best_epoch']
    assert history[best-1]['mcc']==max(row['mcc'] for row in history)==metrics['splits']['val']['mcc']
    runs[label,seed]=run
print('verified',len(runs),'runs')
for split,n in [('val',1577),('test',2268)]:
    d=out/split
    d.mkdir(exist_ok=True)
    expected=cohort.loc[cohort.split==split].set_index('sid').sort_index()
    assert len(expected)==n
    scores=[];pred={};tests=[];votes=[]
    for label in models:
        frames=[];parts=[]
        for seed in range(3):
            if (label,seed) not in runs:continue
            run=runs[label,seed]
            m=read(run/'metrics.json')
            f=pd.read_csv(run/f'{split}_predictions.csv')
            assert f.sid.is_unique and len(f)==n
            fs=f.set_index('sid').sort_index()
            assert fs.index.equals(expected.index)
            for k in ['T','ticker','y']:assert (fs[k].values==expected[k].values).all()
            prob=f[['p_down','p_up']].to_numpy()
            assert np.array_equal(prob.argmax(1),f.prediction)
            score=binary_metrics(f.y,prob)
            assert all(m['splits'][split][k]==v for k,v in score.items())
            scores.append(dict(model=label,seed=seed,best_epoch=m['best_epoch'],**score))
            frames.append(f)
            if label in ['B2','CAF']:
                ids=[]
                with (run/f'{split}_attention.jsonl').open(encoding='utf8') as handle:
                    for line in handle:
                        a=json.loads(line);ids.append(a['sid'])
                        assert abs(sum(a['attention'])-1)<1e-5
                        parts.extend((h,w) for h,w,keep in zip(a['hids'],a['attention'],a['mask']) if keep)
                assert ids==f.sid.tolist()
        if len(frames)==3:
            vote=majority_vote(frames)
            pred[label]=frames+[vote]
            votes.append(dict(model=label,**predictions_metrics(vote.y,vote.prediction)))
            vote.to_csv(d/f'{label}_vote.csv',index=False)
            if parts:
                pd.DataFrame(parts,columns=['hid','attn']).groupby('hid',as_index=False).mean().to_parquet(d/f'attn_{label}_US.parquet',index=False)
    df=pd.DataFrame(scores)
    df.to_csv(d/'seeds.csv',index=False)
    s=df.groupby('model')[['acc','mcc','f1','predicted_up_ratio']].agg(['mean','std'])
    s.columns=['_'.join(c) for c in s.columns]
    s.to_csv(d/'summary.csv')
    print(split,s[['acc_mean','mcc_mean','mcc_std']])
    if len(runs)<15:continue
    pd.DataFrame(votes).to_csv(d/'vote.csv',index=False)
    for base,candidate in [('B2','CAF'),('B6','CAF'),('A6','CAF'),('A7','CAF'),('B2','B6')]:
        for i,method in enumerate(['seed0','seed1','seed2','vote']):
            tests.append(dict(baseline=base,candidate=candidate,method=method,**compare_predictions(pred[base][i],pred[candidate][i])))
    pd.DataFrame(tests).to_csv(d/'significance.csv',index=False)
    print(pd.DataFrame(tests).query('method=="vote"')[['baseline','candidate','mcc_delta','bootstrap_one_sided_p','mcnemar_exact_two_sided_p']].to_string(index=False))
