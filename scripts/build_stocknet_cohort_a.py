"""Data-only exact execution of B's counting rule; no fixed-Lite input adaptation.

No training/inference/LLM calls. Original full-cohort artifacts stay immutable.
Run with Python -I -S. Local Parquet imports occur after network/import guards.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from audit_c_stage23_offline import read,write,sha
from stocknet_rule import gen
from collections import Counter,defaultdict
from datetime import date,timedelta,datetime,timezone
import bisect,csv,math


def main():
    sys.path.append('D:/app/anaconda/Lib/site-packages')
    import pyarrow as pa
    import pyarrow.parquet as pq
    source=ROOT/'artifacts/US'
    before={r['path']:r['sha256'] for r in read(ROOT/'logs/a_formal_manifest.json')['outputs']}
    for path,expected in before.items():assert sha(ROOT/path)==expected
    price_data=pq.read_table(source/'prices.parquet').to_pylist()
    price=defaultdict(list);price_rows=defaultdict(list)
    for row in price_data:
        d=date.fromisoformat(row['date']);m=float('nan') if row['p_close'] is None else float(row['p_close'])
        price[row['ticker']].append((d,m));price_rows[row['ticker']].append(row)
    headlines=pq.read_table(source/'headlines.parquet',columns=['hid','ticker','date']).to_pydict()
    scores=pq.read_table(ROOT/'complexity/US_relevance.parquet',columns=['hid','relevance']).to_pydict()
    score=dict(zip(scores['hid'],scores['relevance']))
    assert len(score)==len(scores['hid'])==len(headlines['hid'])
    assert set(score)==set(headlines['hid'])
    assert all(v is not None and math.isfinite(v) and 0<=v<=10 for v in score.values())
    news_days=defaultdict(set)
    for hid,ticker,d in zip(headlines['hid'],headlines['ticker'],headlines['date']):
        if score[hid]>=8:news_days[ticker].add(date.fromisoformat(d))
    splits=[('train',date(2018,1,1),date(2021,1,1)),('val',date(2021,1,1),date(2021,6,1)),('test',date(2021,6,1),date(2022,1,1))]
    selected=gen(dict(price),dict(news_days),splits,max_n_days=5,require_all=True,thr=True)
    selected.sort(key=lambda x:(x[0],x[1]))
    assert len(selected)==len({(s,t) for s,t,_,_ in selected})
    rows=[];distribution=Counter();insufficient=Counter()
    for ticker,target,split,y in selected:
        daily=sorted(price_rows[ticker],key=lambda x:x['date']);ds=[date.fromisoformat(r['date']) for r in daily]
        i=bisect.bisect_left(ds,target);mv=float(daily[i]['p_close'])
        assert math.isfinite(mv) and not (-.005<=mv<.0055) and y==int(mv>1e-7)
        dmin=target-timedelta(days=4);ts=[d for d in ds if dmin<=d<=target]
        assert bisect.bisect_left(ds,dmin)>0
        assigned={t:[] for t in ts}
        for offset in range(1,6):
            d=target-timedelta(days=offset)
            if d in news_days[ticker]:
                t=next(t for t in ts if t>d);assigned[t].append(d.isoformat())
        assert all(assigned.values())
        distribution[len(ts)]+=1
        history=daily[max(0,i-5):i]
        available=len(history)==5 and all(all(r[k] is not None and math.isfinite(r[k]) for k in ('p_close','p_high','p_low')) for r in history)
        if not available:insufficient[split]+=1
        rows.append(dict(sid=f'US_SN8_{ticker}_{target.isoformat()}',ticker=ticker,target_date=target.isoformat(),
                         split=split,y=y,target_return=mv,news_start=(target-timedelta(days=5)).isoformat(),
                         news_end=(target-timedelta(days=1)).isoformat(),
                         prediction_trading_dates=[t.isoformat() for t in ts],
                         coverage_news_dates=[assigned[t] for t in ts],
                         asof_date=ds[i-1].isoformat(),fixed_five_prior_price_days_available=available))
    dest=ROOT/'artifacts_stocknet_v1/US';dest.mkdir(parents=True,exist_ok=True)
    output=dest/'cohort.parquet'
    if output.exists():raise ValueError('Cohort already exists; verify the recorded batch instead of silently regenerating')
    pq.write_table(pa.Table.from_pylist(rows),output)
    assert pq.read_table(output).to_pylist()==rows
    with (dest/'cohort.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['sid','ticker','target_date','asof_date','split','y','target_return','fixed_five_prior_price_days_available'])
        w.writeheader();w.writerows({k:r[k] for k in w.fieldnames} for r in rows)
    counts={s:{'rows':sum(r['split']==s for r in rows),'up':sum(r['y'] for r in rows if r['split']==s)} for s,_,_ in splits}
    for c in counts.values():c.update(down=c['rows']-c['up'],up_ratio=c['up']/c['rows'])
    manifest={'variant':'US-stocknet-rule-rel8-cohort-v1','stage':'exact_B_rule_cohort_only_input_contract_pending',
              'created_utc':datetime.now(timezone.utc).isoformat(),'rows':len(rows),'splits':counts,
              'split_ratios':{s:counts[s]['rows']/counts['train']['rows'] for s in counts},
              'trading_steps_distribution':dict(distribution),'insufficient_fixed_five_day_price_history':dict(insufficient),
              'rule':{'target':'actual return on target_date','neutral_interval_dropped':'[-0.005,0.0055), exactly as B code',
                      'max_n_days':5,'require_all':True,'relevance_threshold_for_coverage':8,
                      'news_dates':'[target_date-5 calendar days,target_date-1 calendar day]',
                      'prediction_slots':'observed stock trading dates within [target_date-4,target_date]',
                      'assignment':'each news calendar date assigned to first strictly later prediction trading date'},
              'original_stocknet_source_verification':'Paper verified; exact upstream DataPipe source not yet retrieved. Supplied B counting code is recorded byte-for-byte.',
              'research_status':'post-hoc sensitivity: full-cohort results and B4 new-cohort score were already known before this batch',
              'inputs':{str(p.relative_to(ROOT)):sha(p) for p in (source/'prices.parquet',source/'headlines.parquet',ROOT/'complexity/US_relevance.parquet')},
              'code':{p:sha(ROOT/p) for p in ('scripts/stocknet_rule.py','scripts/build_stocknet_cohort_a.py')},
              'outputs':{str(p.relative_to(ROOT)):sha(p) for p in (output,dest/'cohort.csv')},
              'original_formal_outputs_unchanged':all(sha(ROOT/p)==v for p,v in before.items()),
              'no_model_inputs_generated_yet':True,'no_training_or_test_inference':True}
    write(dest/'cohort_manifest.json',manifest)
    print(__import__('json').dumps(manifest,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
