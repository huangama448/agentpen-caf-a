"""Audit completed validation-only runs and preserve hash-matched runtime sources."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from eval.metrics import binary_metrics


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    old_archive = ROOT / "deliverables/incoming/A_source_before_auxiliary.zip"
    current_archive = ROOT / "deliverables/A_stage2_source.zip"
    if not old_archive.exists() and current_archive.exists():
        old_archive.write_bytes(current_archive.read_bytes())
    recovered = {}
    if old_archive.exists():
        with zipfile.ZipFile(old_archive) as z:
            recovered = {name: z.read(name) for name in z.namelist() if name.endswith('.py')}
    c_root = ROOT / "deliverables/incoming/source_C/agentpen-caf-a-c-caf"
    samples = pd.read_parquet(ROOT / "artifacts/US/samples.parquet")
    val = samples.loc[samples['split'].eq('val')].set_index('sid')
    output = []
    for folder in sorted((ROOT / "results").iterdir()):
        if not folder.is_dir() or not any(s in folder.name for s in ('A_tune_', 'A_aux_tune_', 'A_diagnostic_')):
            continue
        if not (folder / 'metrics.json').exists():
            continue
        meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
        metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
        assert meta['validation_only'] and not meta['synthetic_only']
        assert meta['config']['market'] == 'US'
        assert not list(folder.glob('test_*')), 'Unexpected test evaluation in tuning run'
        p = pd.read_csv(folder / 'val_predictions.csv', dtype={'sid': str, 'ticker': str, 'T': str})
        assert p.sid.is_unique and set(p.sid) == set(val.index)
        joined = val.loc[p.sid]
        np.testing.assert_array_equal(p.y, joined.y)
        np.testing.assert_array_equal(p['T'], joined['T'])
        np.testing.assert_array_equal(p.ticker, joined.ticker)
        measured = binary_metrics(p.y.to_numpy(), p[['p_down', 'p_up']].to_numpy())
        for key, value in measured.items():
            assert np.isclose(value, metrics['splits']['val'][key], rtol=0, atol=1e-12), key
        np.testing.assert_array_equal(p.prediction, p[['p_down', 'p_up']].to_numpy().argmax(1))
        source_paths = []
        for name, expected in meta['source_sha256'].items():
            saved = folder / 'runtime_source' / name
            options = [path.read_bytes() for path in (saved, ROOT / name, c_root / name) if path.is_file()]
            if name in recovered:
                options.append(recovered[name])
            data = next((data for data in options if sha(data) == expected), None)
            if data is None:
                raise ValueError(f'Cannot recover exact runtime source: {folder.name}/{name}')
            saved.parent.mkdir(parents=True, exist_ok=True)
            if not saved.exists():
                saved.write_bytes(data)
            assert sha(saved.read_bytes()) == expected
            source_paths.append({'path': name, 'sha256': expected})
        output.append({'run': folder.relative_to(ROOT).as_posix(), 'val_rows': len(p),
                       'validation_metrics_recomputed': measured, 'test_outputs_absent': True,
                       'runtime_sources_preserved': source_paths,
                       'best_checkpoint_sha256': sha((folder / 'best.pt').read_bytes())})
    target = ROOT / 'logs/a_tuning_verification.json'
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'completed_runs_verified': len(output), 'output': str(target)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
