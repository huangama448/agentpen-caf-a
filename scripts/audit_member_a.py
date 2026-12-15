"""AI-assisted report audit. Reads frozen predictions; never trains or changes results."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'report/member_a'
RESULT = ROOT / 'results/probe_ext'
BASE = 'b2d0c72dc200e880926a1544013093f846100398'


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def same(a, b):
    if not np.allclose(a, b, atol=2e-12, rtol=0):
        raise AssertionError(f'Numeric mismatch {a} versus {b}')


def scores(frame):
    """Recalculate per-seed AUCs before averaging, preserving A's reporting rule."""
    values = np.array([roc_auc_score(frame.y, frame[f'mlp{i}']) for i in range(3)])
    return dict(confidence=roc_auc_score(frame.y, frame.confidence),
                lr=roc_auc_score(frame.y, frame.lr),
                mlp=values.mean(), sd=values.std(ddof=1))


def holm(p):
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum(1, np.maximum.accumulate(np.asarray(p)[order] *
                                                 np.arange(len(p), 0, -1)))
    out = np.empty(len(p))
    out[order] = adjusted
    return out


def audit(require_build=False):
    checks = {}
    frozen = load(REPORT / 'provenance/result_sources_sha256.json')
    canonical = load(REPORT / 'provenance/result_sources_canonical_sha256.json')
    newline_differences = 0
    for name, digest in frozen.items():
        content = (ROOT / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            assert Path(name).suffix in ['.json', '.csv', '.md'], name
            assert hashlib.sha256(content.replace(b'\r\n', b'\n')).hexdigest() == canonical[name], name
            newline_differences += 1
    diff = subprocess.run(['git', 'diff', '--exit-code', BASE, '--', 'results/probe_ext'],
                          cwd=ROOT, capture_output=True, text=True, check=False)
    assert diff.returncode == 0, 'Tracked frozen results changed'
    checks['frozen_result_files_sha256'] = len(frozen)
    checks['text_files_matching_after_CRLF_to_LF_only'] = newline_differences
    checks['result_base_commit'] = BASE

    data = load(RESULT / 'probe_ext.json')
    for row in data['retest']:
        frame = pd.read_csv(RESULT / f"preds/retest_{row['market']}_{row['target']}.csv",
                            float_precision='round_trip')
        assert len(frame) == row['n'] and frame.hid.is_unique
        for key in ['confidence', 'probe']:
            same(roc_auc_score(frame.y, frame[key]), row[key])
    checks['independent_retests_recomputed'] = len(data['retest'])

    for row in data['main']:
        frame = pd.read_csv(RESULT / f"preds/{row['market']}_{row['target']}_L{row['layer']}_on_{row['market']}.csv",
                            float_precision='round_trip')
        if row['subset'] == 'val':
            frame = frame.loc[frame.split == 'val']
        assert len(frame) == row['n'] and frame.hid.is_unique
        values = scores(frame)
        for key, value in values.items():
            same(value, row[key])
        for contrast, left, right in [('mlp_lr', 'mlp', 'lr'),
                                     ('mlp_base', 'mlp', 'confidence'),
                                     ('lr_base', 'lr', 'confidence')]:
            same(values[left] - values[right], row[contrast]['delta'])
    checks['main_and_validation_records_recomputed'] = len(data['main'])

    for row in load(REPORT / 'provenance/baseline_numbers.json'):
        market, target = row['market'], row['target']
        frame = pd.read_csv(RESULT / f'preds/{market}_{target}_L27_on_{market}.csv',
                            index_col='hid', float_precision='round_trip')
        assert len(frame) == row['n']
        surface = pd.read_csv(RESULT / f'ablation/surface_{market}_{target}.csv', index_col='hid').loc[frame.index]
        gte = pd.read_csv(RESULT / f'ablation/gte_{market}_{target}.csv', index_col='hid',
                          float_precision='round_trip').loc[frame.index]
        same(roc_auc_score(frame.y, surface.lr), row['surface'])
        same(roc_auc_score(frame.y, gte.lr), row['gte_lr'])
        values = [roc_auc_score(frame.y, gte[f'mlp{i}']) for i in range(3)]
        same(np.mean(values), row['gte_mlp_mean'])
        same(np.std(values, ddof=1), row['gte_mlp_sd'])
    checks['surface_and_gte_tasks_recomputed'] = 4

    for row in data['transfer']:
        frame = pd.read_csv(RESULT / f"preds/{row['source']}_{row['target']}_L27_on_{row['destination']}.csv",
                            float_precision='round_trip')
        same(scores(frame)[row['model'].lower()], row['transfer'])
    checks['transfer_records_recomputed'] = len(data['transfer'])
    for row in data['learning']:
        for key in ['lr', 'mlp']:
            same(np.mean(row['scores'][key]), row[key])
            if row[key + '_sd'] is not None:
                same(np.std(row['scores'][key], ddof=1), row[key + '_sd'])
    checks['learning_records_aggregations'] = len(data['learning'])

    table = pd.read_csv(RESULT / 'holm.csv', float_precision='round_trip')
    assert len(table) == 144
    for subset, group in table.groupby('subset', sort=False):
        assert len(group) == 72
        same(holm(group.p.to_numpy()), group.global_p.to_numpy())
        for _, family in group.groupby('contrast', sort=False):
            assert len(family) == 24
            same(holm(family.p.to_numpy()), family.family_p.to_numpy())
        for row in group.itertuples():
            source = next(r for r in data['main'] if (r['subset'], r['market'], r['target'], r['layer']) ==
                          (row.subset, row.market, row.target, row.layer))[row.contrast]
            for expected, key in [(row.delta, 'delta'), (row.low, 'lo'), (row.high, 'hi')]:
                same(expected, source[key])
    checks['holm_rows_independently_recomputed'] = len(table)
    controls = load(RESULT / 'ablation/S5_all_seeds_diagnostic.json')
    assert len(controls) == 12 and any(r['alarm'] for r in controls)
    checks['S5_status'] = 'failed_control_preserved'

    predictions = list((RESULT / 'preds').glob('*.parquet'))
    expected = {f'{method}_{target}_{market}.parquet'
                for method in ['mlp_L27', 'lr_L27', 'surface', 'gte']
                for target in ['D', 'flip'] for market in ['US', 'CN']}
    assert {p.name for p in predictions} >= expected
    for name in sorted(expected):
        frame = pd.read_parquet(RESULT / 'preds' / name)
        assert len(frame) == 2300 and frame.columns.tolist() == ['hid', 'score']
        assert frame.hid.is_unique and np.isfinite(frame.score).all()
    checks['unchanged_U1_files_validated'] = 16

    sections = list((REPORT / 'sections').glob('*.tex'))
    tex_files = sections + list((REPORT / 'tables').glob('*.tex')) + list((REPORT / 'figures').glob('*.tex'))
    combined = '\n'.join(p.read_text(encoding='utf8') for p in tex_files)
    keys = set(re.findall(r'@\w+\{([^,]+),', (REPORT / 'references_a.bib').read_text(encoding='utf8')))
    citations = set()
    for group in re.findall(r'\\cite\w*\*?(?:\[[^]]*\])*\{([^}]+)\}', combined):
        citations.update(key.strip() for key in group.split(','))
    assert citations <= keys and len(keys) == 16
    related = (REPORT / 'sections/02_related.tex').read_text(encoding='utf8')
    related_keys = {key.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}', related) for key in group.split(',')}
    assert len(related_keys) >= 10
    labels = re.findall(r'\\label\{([^}]+)\}', combined)
    assert len(labels) == len(set(labels)), 'Duplicate LaTeX labels'
    for reference in re.findall(r'\\ref\{([^}]+)\}', combined):
        assert reference in labels, reference
    for name in re.findall(r'\\input\{([^}]+)\}', combined):
        assert (ROOT / (name + '.tex')).is_file(), name
    for path in sections:
        content = '\n'.join(line for line in path.read_text(encoding='utf8').splitlines()
                            if not line.lstrip().startswith('%'))
        assert not re.search(r'\\(?:documentclass|setcounter|appendix|bibliography)\b', content), path
    checks['bibtex_entries'] = len(keys)
    checks['related_work_citations'] = len(related_keys)
    checks['section_fragments'] = len(sections)
    checks['unique_labels'] = len(labels)

    log_path = REPORT / 'build/a_preview.log'
    if require_build or log_path.exists():
        log = log_path.read_text(encoding='utf8', errors='replace')
        for bad in ['undefined', 'Overfull \\hbox', 'Missing character', '! LaTeX Error']:
            assert bad not in log, bad
        bbl = (REPORT / 'build/a_preview.bbl').read_text(encoding='utf8')
        assert len(re.findall(r'\\bibitem', bbl)) == len(keys)
        assert (REPORT / 'a_preview.pdf').stat().st_size > 10000
        checks['latex_compilation'] = 'passed_no_undefined_missing_glyph_or_overfull_hbox'
    else:
        checks['latex_compilation'] = 'not_checked_without_build_cache'
    checks['scientific_status'] = 'report_complete_with_failed_S5_control'
    checks['whole_team_page_limit'] = 'B_must_check_after_merging'
    (REPORT / 'provenance/validation.json').write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-build', action='store_true')
    args = parser.parse_args()
    audit(args.require_build)
