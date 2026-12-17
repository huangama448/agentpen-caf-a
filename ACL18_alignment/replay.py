"""Replay StockNet's sampling order. Output keys only when every observed label matches.
Requires NumPy. python replay.py /path/to/repro
"""
from pathlib import Path
import csv, random, sys, json, re, math
from collections import Counter
import numpy as np
from audit import stocks, phases, dates, ds, root, out
from datetime import date
cohort={(r['stock'],r['date']):int(r['label']) for r in csv.DictReader(open(out/'acl18_keys.csv')) if r['strict']=='1'}
by_stock={}
for s in stocks:
    dt=[l.split()[0] for l in (ds/'price/preprocessed'/(s+'.txt')).read_text().splitlines()]
    by_stock[s]=[[t for t in dt if a.isoformat()<=t<b.isoformat()] for a,b in zip(dates,dates[1:])]

def replay(seed):
    rng=random.Random(seed)
    log=(root/f'results/stocknet/seed_{seed}/train.log').read_text()
    steps=[int(x) for x in re.findall(r'iter: (\d+), batch loss',log)]
    assert steps==list(range(20,2321,20))
    step=0
    for ep in range(15):
        generators={s:None for s in stocks}
        active=stocks[:]
        batch=0
        while active:
            i=rng.randint(0,len(active)-1)
            s=active[i]
            if generators[s] is None:
                ts=by_stock[s][0][:]
                rng.shuffle(ts)
                generators[s]=sum((s,t) in cohort for t in ts)
            if generators[s]==0:
                del active[i]
                continue
            generators[s]-=1
            batch+=1
            if batch==32:
                step+=1
                batch=0
                if step in steps:
                    for sym in stocks:
                        dev=by_stock[sym][1][:]
                        rng.shuffle(dev)
        assert batch==27
    assert step==2325
    order=[]
    for s in stocks:
        ts=by_stock[s][2][:]
        rng.shuffle(ts)
        order.extend((s,t) for t in ts if (s,t) in cohort)
    assert len(order)==len(set(order))==1008
    return order

if __name__=='__main__':
    aligned={}
    for seed in range(5):
        order=replay(seed)
        labels=np.load(root/f'results/stocknet/seed_{seed}/test_y_.npy',allow_pickle=False)
        pred=np.load(root/f'results/stocknet/seed_{seed}/test_y.npy',allow_pickle=False)
        hits=int(np.sum(np.argmax(labels,axis=1)==[cohort[k] for k in order]))
        print('Seed',seed,'matches',hits,'of',len(order))
        if hits==len(order):
            aligned[seed]={k:(i,int(np.argmax(pred[i])),float(pred[i,1])) for i,k in enumerate(order)}
    if len(aligned)!=5:
        raise SystemExit('Cannot establish the original order, no prediction keys exported')
    with (out/'test_aligned.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sid','stock','date','label']+[f's{seed}_{field}' for seed in aligned for field in ['row_zero_based','pred','up_score']])
        for key in sorted(aligned[0]):
            w.writerow(['|'.join(key),*key,cohort[key]]+[i for seed in aligned for i in aligned[seed][key]])
