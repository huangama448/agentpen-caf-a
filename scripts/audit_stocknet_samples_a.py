"""Independent FILE-ONLY audit of every StockNet sample/view against raw columns."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from audit_c_stage23_offline import read, write, sha
from collections import Counter, defaultdict
from datetime import date, timedelta
import json
import math
import struct
import sysconfig


def f32(x): return struct.unpack('f', struct.pack('f', x))[0]


def main():
    sys.path.append(sysconfig.get_paths()['purelib'])
    import pyarrow.parquet as pq
    dest=ROOT/'artifacts_stocknet_v1/US'
    manifest=read(dest/'samples_manifest.json')
    for path, digest in {**manifest['inputs'], **manifest['outputs']}.items():
        assert sha(ROOT/path)==digest, path
    prices=pq.read_table(ROOT/'artifacts/US/prices.parquet').to_pylist()
    price={(r['ticker'],r['date']):r for r in prices}
    calendars=defaultdict(list)
    for r in prices: calendars[r['ticker']].append(r['date'])
    for ds in calendars.values(): ds.sort()
    headlines=pq.read_table(ROOT/'artifacts/US/headlines.parquet').to_pylist()
    headline={r['hid']:r for r in headlines}
    rel=pq.read_table(ROOT/'complexity/US_relevance.parquet').to_pylist()
    scores={r['hid']:r['relevance'] for r in rel}
    p0={r['hid']:r for r in pq.read_table(ROOT/'complexity/US_p0.parquet').to_pylist()}
    byday=defaultdict(list)
    for r in headlines: byday[r['ticker'],r['date']].append(r)
    cohort={r['sid']:r for r in pq.read_table(dest/'cohort.parquet').to_pylist()}
    original=read(ROOT/'logs/a_formal_manifest.json')
    assert all(sha(ROOT/r['path'])==r['sha256'] for r in original['outputs'])
    references={}; report={}
    for name in ('samples','samples_b3','samples_b5'):
        rows=pq.read_table(dest/f'{name}.parquet').to_pylist()
        audits=[json.loads(line) for line in (dest/f'{name}_audit.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(rows)==len(audits)==len(cohort) and {r['sid'] for r in rows}==set(cohort)
        counts=Counter(); empty=0; lost=0
        for r,a in zip(rows,audits):
            sid=r['sid'];c=cohort[sid];t=date.fromisoformat(r['T']);ticker=r['ticker']
            assert sid==a['sid'] and r['T']==r['target_date']==c['target_date']==a['target_date']
            assert r['split']==c['split'] and r['y']==c['y'] and r['sample_variant']==manifest['variant']
            counts[r['split']]+=1
            target=price[ticker,r['T']]
            prev=price[ticker,target['prev_date']]
            movement=target['adjclose']/prev['adjclose']-1
            assert math.isclose(movement,c['target_return'],abs_tol=1e-14,rel_tol=0)
            assert not (-.005<=movement<.0055) and r['y']==int(movement>1e-7)
            slots=[d for d in calendars[ticker] if t-timedelta(days=4)<=date.fromisoformat(d)<=t]
            assert slots==a['prediction_trading_dates']==c['prediction_trading_dates']
            n=len(slots)
            assert r['time_mask']==[1]*n+[0]*(5-n)
            assert r['auxiliary_mask']==[1]*(n-1)+[0]*(6-n)
            assert a['auxiliary_target_dates']==slots[:-1] and all(d<r['T'] for d in a['auxiliary_target_dates'])
            expected_aux=[int(price[ticker,d]['p_close']>0) for d in slots[:-1]]+[0]*(6-n)
            assert r['auxiliary_y']==expected_aux
            expected_features=[]
            for d,feature_date in zip(slots,a['price_dates']):
                assert feature_date==price[ticker,d]['prev_date'] and feature_date<r['T']
                pr=price[ticker,feature_date];pr_prev=price[ticker,pr['prev_date']]
                coeff=pr['adjclose']/pr['close'];denom=pr_prev['adjclose']
                values=[pr['adjclose']/denom-1,pr['high']*coeff/denom-1,pr['low']*coeff/denom-1]
                expected_features.extend(f32(v) for v in values)
            assert r['price_feat']==expected_features+[0.]*(3*(5-n))
            assert r['asof_date']==target['prev_date']
            candidate=[]
            for k in range(1,6): candidate.extend(byday[ticker,(t-timedelta(days=k)).isoformat()])
            assigned=lambda d: next(i for i,s in enumerate(slots) if s>d)
            assert {assigned(h['date']) for h in candidate if scores[h['hid']]>=8}==set(range(n))
            # Independent tuple sort, not the builder's multi-pass selection.
            if name=='samples_b3':
                expected=sorted(candidate,key=lambda h:(-date.fromisoformat(h['date']).toordinal(),h['hid']))[:10]
            else:
                expected=sorted((h for h in candidate if scores[h['hid']]>=8),
                                key=lambda h:(-scores[h['hid']],-date.fromisoformat(h['date']).toordinal(),h['hid']))[:10]
                if name=='samples_b5':
                    expected=[h for h in expected if abs(p0[h['hid']]['p0_up']-p0[h['hid']]['p0_down'])>=.1]
            k=len(expected)
            assert r['hids']==[h['hid'] for h in expected]+['']*(10-k)
            assert r['day_idx']==[assigned(h['date']) for h in expected]+[0]*(10-k)
            assert r['mask']==[1]*k+[0]*(10-k)
            assert all(headline[h]['ticker']==ticker and t-timedelta(days=5)<=date.fromisoformat(headline[h]['date'])<t for h in r['hids'][:k])
            common={key:value for key,value in r.items() if key not in ('hids','day_idx','mask')}
            if name=='samples': references[sid]=common
            else: assert common==references[sid]
            empty+=int(k==0);lost+=int(set(r['day_idx'][:k])!=set(range(n)))
        assert empty==manifest['views'][name]['empty'] and lost==manifest['views'][name]['coverage_lost_after_top10']
        report[name]=dict(rows=len(rows),splits=dict(counts),empty_news_windows=empty,coverage_lost_after_top10=lost,
                          exact_B_cohort=True,raw_price_recomputed=True,no_target_day_price_or_news=True,
                          all_slots_and_rankings_verified=True,paired_views=True)
    receipt=dict(status='PASS',variant=manifest['variant'],checks=report,original_six_formal_tables_unchanged=True,
                 data_only_no_models_loaded=True,inputs_outputs_sha256_verified=True)
    write(ROOT/'logs/a_stocknet_independent_audit.json',receipt)
    write(dest/'independent_audit.json',receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
