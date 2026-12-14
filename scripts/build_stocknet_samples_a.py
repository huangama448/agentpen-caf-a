"""Build model-ready US views from B's EXACT frozen cohort (file analysis only).

Run: python -I -S scripts/build_stocknet_samples_a.py
No model imports, LLM calls, inference, training or network access.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from audit_c_stage23_offline import read, write, sha
from collections import Counter, defaultdict
from datetime import date
import bisect
import json
import math
import sysconfig

VARIANT = 'US-stocknet-rel8-aligned-v1'


def select_views(candidates, scores, probabilities):
    # Stable ties match A's original Lite views. B3 never filters by P0.
    latest = sorted(candidates, key=lambda r: r['hid'])
    latest.sort(key=lambda r: r['date'], reverse=True)
    main = [r for r in latest if scores[r['hid']] >= 8]
    main.sort(key=lambda r: scores[r['hid']], reverse=True)
    main = main[:10]
    filtered = [r for r in main if abs(probabilities[r['hid']][0] - probabilities[r['hid']][1]) >= .1]
    return {'samples': main, 'samples_b3': latest[:10], 'samples_b5': filtered}


def main():
    sys.path.append(sysconfig.get_paths()['purelib'])
    import pyarrow as pa
    import pyarrow.parquet as pq
    dest = ROOT / 'artifacts_stocknet_v1/US'
    if (dest / 'samples.parquet').exists():
        raise RuntimeError('Refuse to replace an existing frozen batch')
    original = {r['path']: r['sha256'] for r in read(ROOT / 'logs/a_formal_manifest.json')['outputs']}
    assert all(sha(ROOT / p) == s for p, s in original.items())
    cm = read(dest / 'cohort_manifest.json')
    for p, s in {**cm['inputs'], **cm['outputs']}.items():
        assert sha(ROOT / p) == s, p
    cohort = pq.read_table(dest / 'cohort.parquet').to_pylist()
    daily = defaultdict(list)
    for r in pq.read_table(ROOT / 'artifacts/US/prices.parquet').to_pylist():
        daily[r['ticker']].append(r)
    positions = {}
    for ticker, rows in daily.items():
        rows.sort(key=lambda r: r['date'])
        positions[ticker] = {r['date']: i for i, r in enumerate(rows)}
    news = defaultdict(list)
    headlines = pq.read_table(ROOT / 'artifacts/US/headlines.parquet', columns=['hid', 'ticker', 'date']).to_pylist()
    for r in headlines:
        news[r['ticker']].append(r)
    ndates = {}
    for ticker, rows in news.items():
        rows.sort(key=lambda r: (r['date'], r['hid']))
        ndates[ticker] = [r['date'] for r in rows]
    rel = pq.read_table(ROOT / 'complexity/US_relevance.parquet').to_pydict()
    scores = dict(zip(rel['hid'], rel['relevance']))
    p0_path = ROOT / 'complexity/US_p0.parquet'
    p0 = pq.read_table(p0_path, columns=['hid', 'p0_up', 'p0_down', 'p0_unc']).to_pylist()
    probabilities = {r['hid']: (r['p0_up'], r['p0_down'], r['p0_unc']) for r in p0}
    hids = {r['hid'] for r in headlines}
    assert len(hids) == len(headlines) == len(scores) == len(probabilities)
    assert set(scores) == set(probabilities) == hids
    assert all(math.isfinite(v) and 0 <= v <= 10 for v in scores.values())
    assert all(all(math.isfinite(v) and 0 <= v <= 1 for v in p) and abs(sum(p) - 1) <= 1e-5 for p in probabilities.values())
    schema = pa.schema([
        ('sid', pa.string()), ('ticker', pa.string()), ('T', pa.string()), ('split', pa.string()), ('y', pa.int8()),
        ('price_feat', pa.list_(pa.float32(), 15)), ('hids', pa.list_(pa.string(), 10)),
        ('day_idx', pa.list_(pa.int8(), 10)), ('mask', pa.list_(pa.int8(), 10)),
        ('sample_variant', pa.string()), ('target_date', pa.string()), ('asof_date', pa.string()),
        ('time_mask', pa.list_(pa.int8(), 5)), ('auxiliary_y', pa.list_(pa.int8(), 5)),
        ('auxiliary_mask', pa.list_(pa.int8(), 5))])
    views = {k: [] for k in ('samples', 'samples_b3', 'samples_b5')}
    audits = {k: [] for k in views}
    excluded = []
    stats = {k: {'empty': 0, 'coverage_lost_after_top10': 0, 'active_titles': 0} for k in views}
    for c in cohort:
        ticker, target = c['ticker'], c['target_date']
        prices = daily[ticker]
        ts = c['prediction_trading_dates']
        loc = [positions[ticker][t] for t in ts]
        assert 1 <= len(ts) <= 5 and ts[-1] == target and all(i > 0 for i in loc)
        price_rows = [prices[i - 1] for i in loc]
        if not all(r[k] is not None and math.isfinite(r[k]) for r in price_rows for k in ('p_close', 'p_high', 'p_low')):
            excluded.append({'sid': c['sid'], 'split': c['split'], 'reason': 'previous-trading-day normalized feature unavailable'})
            continue
        assert all(r['date'] < target for r in price_rows)
        assert int(prices[loc[-1]]['p_close'] > 1e-7) == c['y']
        n = len(ts)
        common = dict(sid=c['sid'], ticker=ticker, T=target, split=c['split'], y=c['y'],
                      price_feat=[r[k] for r in price_rows for k in ('p_close', 'p_high', 'p_low')] + [0.] * (3 * (5 - n)),
                      sample_variant=VARIANT, target_date=target, asof_date=c['asof_date'],
                      time_mask=[1] * n + [0] * (5 - n),
                      # Historical prediction steps only; final main target is never an auxiliary label.
                      auxiliary_y=[int(prices[i]['p_close'] > 0) for i in loc[:-1]] + [0] * (6 - n),
                      auxiliary_mask=[1] * (n - 1) + [0] * (6 - n))
        ds = ndates[ticker]
        start, stop = bisect.bisect_left(ds, c['news_start']), bisect.bisect_right(ds, c['news_end'])
        candidates = news[ticker][start:stop]
        for r in candidates:
            assert c['news_start'] <= r['date'] <= c['news_end'] < target
        coverage = {bisect.bisect_right(ts, r['date']) for r in candidates if scores[r['hid']] >= 8}
        assert coverage == set(range(n))
        for view, selected in select_views(candidates, scores, probabilities).items():
            days = [bisect.bisect_right(ts, r['date']) for r in selected]
            assert all(0 <= d < n for d in days)
            k = len(selected)
            views[view].append(dict(common, hids=[r['hid'] for r in selected] + [''] * (10-k),
                                    day_idx=days + [0] * (10-k), mask=[1] * k + [0] * (10-k)))
            stats[view]['empty'] += int(not k)
            stats[view]['coverage_lost_after_top10'] += int(set(days) != set(range(n)))
            stats[view]['active_titles'] += k
            audits[view].append(dict(sid=c['sid'], target_date=target, target_return=c['target_return'],
                                     prediction_trading_dates=ts, price_dates=[r['date'] for r in price_rows],
                                     feature_previous_dates=[r['prev_date'] for r in price_rows],
                                     auxiliary_target_dates=ts[:-1], headline_dates=[r['date'] for r in selected],
                                     headline_prediction_dates=[ts[d] for d in days],
                                     coverage_before_top10=True, coverage_after_top10=set(days) == set(range(n))))
    for name, rows in views.items():
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), dest / f'{name}.parquet')
        check = pq.read_table(dest / f'{name}.parquet').to_pylist()
        assert len(check) == len(rows)
        with (dest / f'{name}_audit.jsonl').open('w', encoding='utf-8') as f:
            for a in audits[name]: f.write(json.dumps(a, ensure_ascii=False, allow_nan=False) + '\n')
    for name in ('samples_b3', 'samples_b5'):
        for a, b in zip(views['samples'], views[name]):
            assert all(a[k] == b[k] for k in common)
    counts = {}
    for split in ('train', 'val', 'test'):
        subset = [r for r in views['samples'] if r['split'] == split]
        counts[split] = dict(rows=len(subset), up=sum(r['y'] for r in subset))
        counts[split]['down'] = len(subset) - counts[split]['up']
    original_unchanged = all(sha(ROOT / p) == s for p, s in original.items())
    assert original_unchanged
    files = [p for p in dest.iterdir() if p.name.startswith('samples')]
    manifest = dict(variant=VARIANT, stage='model_ready_requires_time_mask_aware_loader',
                    exact_B_cohort_rows=len(cohort), model_ready_rows=len(views['samples']), splits=counts,
                    excluded=excluded, views=stats,
                    temporal_contract={'T': 'actual prediction day, NOT legacy input cutoff',
                        'news': '[T-5,T-1] calendar dates', 'steps': 'observed stock trading days within [T-4,T]',
                        'price': 'previous stock trading day for EACH prediction step; zero right padding',
                        'time_mask': 'valid prefix; GRU must stop at last valid step',
                        'auxiliary': 'direction of historical prediction steps, exclude final T and all padding',
                        'selection': 'B2 relevance>=8, relevance desc/date desc/hid asc, global top10; B3 latest10 no relevance/P0 filtering; B5 delete from B2 top10 if abs(P0up-P0down)<0.1, no refill'},
                    lite_limitations=['GTE and Lite attention/GRU retained; not a full reproduction of StockNet CVAE',
                                      'Daily coverage is checked before global top10; clipping may lose a step corpus. Counts disclosed per view.',
                                      'Observed stock calendar follows B code; no additional exchange calendar introduced.'],
                    research_status=cm['research_status'], no_training_or_inference=True,
                    original_formal_outputs_unchanged=original_unchanged,
                    inputs={**cm['inputs'], str(p0_path.relative_to(ROOT)): sha(p0_path),
                            'artifacts_stocknet_v1/US/cohort.parquet': sha(dest/'cohort.parquet')},
                    outputs={str(p.relative_to(ROOT)): sha(p) for p in files})
    write(dest / 'samples_manifest.json', manifest)
    write(ROOT / 'logs/a_stocknet_samples_build.json', manifest)
    print(json.dumps({k: manifest[k] for k in ('variant', 'exact_B_cohort_rows', 'model_ready_rows', 'splits', 'excluded', 'views')}, ensure_ascii=True, indent=2))


if __name__ == '__main__': main()
