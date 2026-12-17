"""Post-hoc audit of the prior five seeds. No model selection or training."""
import math, re, csv, json, sys, statistics
from pathlib import Path
root=Path(sys.argv[1]).resolve()
out=Path(__file__).resolve().parent
rows=list(csv.DictReader((out/'test_aligned.csv').open()))
keys={r['sid']:r for r in csv.DictReader((out/'acl18_keys.csv').open()) if r['strict']=='1' and r['split']=='test'}
assert len(rows)==len(keys)==1008 and {r['sid'] for r in rows}==set(keys)
assert all(r['label']==keys[r['sid']]['label'] for r in rows)
def score(block,method):
    def prediction(row):
        if method=='vote':
            return int(sum(int(row['s%d_pred'%s]) for s in range(5))>=3)
        return int(row['s%d_pred'%method])
    pairs=[(prediction(r),int(r['label'])) for r in block]
    tp,fp,tn,fn=[pairs.count(c) for c in [(1,1),(1,0),(0,0),(0,1)]]
    denom=math.sqrt((tp+fn)*(tn+fp)*(tp+fp)*(tn+fn))
    mcc=(tp*tn-fp*fn)/denom if denom else None
    return dict(n=len(block),actual_up=tp+fn,predicted_up=tp+fp,tp=tp,fp=fp,tn=tn,fn=fn,acc=(tp+tn)/len(block),mcc=mcc)
stats=[]
for section,block in [('all',rows),('text_changed',[r for r in rows if keys[r['sid']]['paper_changes_text']=='1']),('text_unchanged',[r for r in rows if keys[r['sid']]['paper_changes_text']=='0'])]:
    for method in [0,1,2,3,4,'vote']:
        res=score(block,method)
        if section=='all' and method!='vote':
            orig=json.loads((root/f'results/stocknet/seed_{method}/test_result.json').read_text())
            assert all(orig[k]==res[k] for k in ('n','acc','mcc'))
        stats.append(dict(section=section,method=method,**res))
    print(section,'mean ACC',statistics.mean(r['acc'] for r in stats[-6:-1]),'vote',stats[-1])
checks=[]
for s in range(5):
    log=(root/f'results/stocknet/seed_{s}/train.log').read_text()
    pre=log.split('session restored!')[0]
    steps=re.findall(r'iter: (\d+), batch loss',pre)
    evals=re.findall(r'Eval, eval loss: (\S+), acc: (\S+), mcc: (\S+)',pre)
    assert len(steps)==len(evals)==116
    metrics=[(int(step),float(acc),None if mcc=='None' else float(mcc)) for step,(_,acc,mcc) in zip(steps,evals)]
    defined=[m for m in metrics if m[-1]!=None]
    best=max(defined,key=lambda x:x[2])
    checks.append(dict(seed=s,n_eval=len(steps),n_null=len(steps)-len(defined),dev_peak_step=best[0],dev_peak_mcc=best[2],dev_peak_acc=best[1],dev_final_step=metrics[-1][0],dev_final_mcc=metrics[-1][2],dev_final_acc=metrics[-1][1]))
    print(checks[-1])
for file,data in [('aligned_scores.csv',stats),('dev_check.csv',checks)]:
    with (out/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
