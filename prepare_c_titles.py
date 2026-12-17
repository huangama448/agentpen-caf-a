"""Recover the exact headlines used by Joint from upstream ZIPs, without rerunning Qwen."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'AgentPEN-Joint' / 'data'
MARKETS = ('AgentPEN-US', 'CMIN-US', 'CMIN-CN')


def read_ap(archive, selected):
    with ZipFile(archive) as z:
        roots = {v.split('/tweet/preprocessed/')[0] for v in z.namelist()
                 if '/tweet/preprocessed/' in v}
        if len(roots) != 1:
            raise ValueError('Use the upstream AgentPEN-US source ZIP with one root directory')
        base = roots.pop()
        rows = []
        for (ticker, day), group in selected.groupby(['source', 'file_date']):
            lines = z.read(f'{base}/tweet/preprocessed/{ticker}/{day}').splitlines()
            for hid in group.hid:
                i = int(hid.rsplit('_', 1)[1])
                if i < 1 or hid != f'AP_{ticker}_{day}_{i}':
                    raise ValueError(f'Unexpected AgentPEN-US identifier: {hid}')
                text = ' '.join(json.loads(lines[i - 1])['text']).strip()
                rows.append((hid, ticker, day, text))
    return pd.DataFrame(rows, columns=['hid', 'ticker', 'date', 'text'])


def read_cmin(archive, market, selected):
    with ZipFile(archive) as z:
        raw = z.read(f'artifacts/{market}/headlines.parquet')
    df = pd.read_parquet(io.BytesIO(raw), columns=['hid', 'ticker', 'date', 'text'])
    if not df.hid.is_unique:
        raise ValueError('Repeated headline ID in source')
    return df.loc[df.hid.isin(selected.hid)].copy()


def identity(df):
    h = hashlib.sha256()
    for row in df.sort_values('hid')[['hid', 'ticker', 'date', 'text']].itertuples(index=False, name=None):
        h.update((json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n').encode())
    return h.hexdigest()


def recover(ds, archive):
    meta = json.loads((DATA / f'{ds}.json').read_text())
    path = DATA / f'{ds}_chosen.parquet'
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta['chosen_sha']:
        raise ValueError(f'Unexpected Joint index: {path}')
    slots = pd.read_parquet(path, columns=['sample', 'slot', 'hid', 'source', 'file_date'])
    selected = slots[['hid', 'source', 'file_date']].drop_duplicates()
    if not selected.hid.is_unique or slots.duplicated(['sample', 'slot']).any():
        raise ValueError('Conflicting headline IDs or duplicate slots')
    df = read_ap(archive, selected) if ds == MARKETS[0] else read_cmin(archive, ds[-2:], selected)
    joined = slots.merge(df, on='hid', how='left', validate='many_to_one')
    if not (joined.ticker.eq(joined.source).all() and joined.date.eq(joined.file_date).all()
            and joined.text.fillna('').str.strip().ne('').all() and len(joined) == meta['slots']):
        raise ValueError('Missing text or wrong source ticker/date')
    if identity(df) != json.loads((ROOT / 'headline-identities.json').read_text())[ds]:
        raise ValueError('The selected title strings differ from the original Joint input')
    print(f'{ds}: {len(df):,} unique IDs, {len(joined):,} slots, verified')
    return df.sort_values('hid').reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=MARKETS)
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path, help='Optional local output Parquet. By default only verify.')
    a = p.parse_args()
    df = recover(a.dataset, a.archive)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open('xb') as stream:
            df.to_parquet(stream, index=False, compression='zstd')


if __name__ == '__main__':
    main()
