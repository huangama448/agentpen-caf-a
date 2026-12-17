"""Rescore existing tweets-only predictions. No inference with Google News."""
import csv,json,math,statistics
from pathlib import Path
folder=Path(__file__).resolve().parent
rows=list(csv.DictReader((folder/'public_sample_keys.csv').open()))
preds=list(csv.DictReader((folder.parent/'ACL18_alignment/test_aligned.csv').open()))
sids={r['sid']:r for r in rows if r['split']=='test' and int(r['price_filter']) and int(r['acl_full'])}
assert set(sids)=={p['sid'] for p in preds} and all(sids[p['sid']]['up']==p['label'] for p in preds)
results=[]
for rule,cond in [('original_acl',lambda a:True),('overlap_filename',lambda a:int(a['ap_full'])),('overlap_exclude_later',lambda a:int(a['ap_full']) and not int(a['future_any'])),('overlap_gmt',lambda a:int(a['ap_gmt_full']))]:
    group=[p for p in preds if cond(sids[p['sid']])]
    accuracies=[]
    mccs=[]
    for seed in range(5):
        pairs=[(int(p['s%d_pred'%seed]),int(p['label'])) for p in group]
        tp,fp,tn,fn=[pairs.count(k) for k in [(1,1),(1,0),(0,0),(0,1)]]
        den=math.sqrt((tp+fn)*(tn+fp)*(tp+fp)*(tn+fn))
        acc=100*(tp+tn)/len(group)
        mcc=(tp*tn-fp*fn)/den if den else None
        accuracies.append(acc)
        if mcc is not None:mccs.append(mcc)
        results.append(dict(rule=rule,seed=seed,n=len(group),up=tp+fn,acc_pct=acc,mcc=mcc,tp=tp,fp=fp,tn=tn,fn=fn))
    print(rule,len(group),tp+fn,statistics.mean(accuracies),statistics.stdev(accuracies),len(mccs),statistics.mean(mccs))
with (folder/'old_predictions_rescored.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
print('AP date discrepancies',[(s,d) for s,d in json.loads((folder/'date_check.json').read_text())['by_ticker'].items() if d.get('later')])
print('AP baseline discrete accuracy check')
for dataset,n,acc in [('AgentPEN-US',984,53.12),('CMIN-US',862,52.46),('CMIN-CN',1040,54.53)]:
    k=math.floor(n*acc/100)
    print(dataset,n,acc,k,k*100/n,(k+1)*100/n)
