"""Restore the frozen Joint data, with optional checkpoints and diagnostic runs (Python 3.11+)."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
H = ROOT / 'AgentPEN-Joint'
URL = 'https://github.com/huangama448/agentpen-caf-a/releases/download/repro-agentpen-v1/'
ASSETS = json.loads((ROOT / 'release-assets.json').read_text())
EXPECTED = {name: sha for sha, name in (s.split('  ', 1) for s in
            (H / 'SHA256SUMS.txt').read_text().splitlines())}


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def location(name):
    path = H / name
    if name not in EXPECTED or not path.resolve().is_relative_to(H.resolve()):
        raise ValueError(f'Unexpected path: {name}')
    return path


def present(name):
    path = location(name)
    if not path.exists():
        return False
    if digest(path) != EXPECTED[name]:
        raise ValueError(f'Local file differs from original. Back it up first: {path}')
    return True


def install(name, source):
    path = location(name)
    if present(name):
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix='.part') as f:
        tmp = Path(f.name)
        try:
            copyfileobj(source, f)
            f.close()
            if digest(tmp) != EXPECTED[name]:
                raise ValueError(f'File checksum failed: {name}')
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def fetch(asset, local, legacy_path=None):
    meta = ASSETS[asset]
    print(f'{asset} ({meta["bytes"]/1e6:.1f} MB)', flush=True)
    for attempt in range(3):
        try:
            with NamedTemporaryFile(suffix='.part') as tmp:
                stream = (local / asset).open('rb') if local else urlopen(URL + asset, timeout=180)
                with stream:
                    copyfileobj(stream, tmp)
                tmp.flush()
                if tmp.tell() != meta['bytes'] or digest(Path(tmp.name)) != meta['sha256']:
                    raise OSError(f'Asset checksum failed: {asset}')
                tmp.seek(0)
                if legacy_path is not None:
                    with NamedTemporaryFile(dir=legacy_path.parent, suffix='.part', delete=False) as out:
                        part = Path(out.name)
                        try:
                            copyfileobj(tmp, out)
                            out.close()
                            part.replace(legacy_path)
                        finally:
                            part.unlink(missing_ok=True)
                elif asset.endswith('.npz'):
                    install('data/' + asset, tmp)
                else:
                    with ZipFile(tmp) as z:
                        for entry in z.infolist():
                            with z.open(entry) as src:
                                install(entry.filename, src)
            return
        except OSError:
            if local or attempt == 2:
                raise
            sleep(3 * (attempt + 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints', action='store_true', help='Also restore all 12 main checkpoints')
    p.add_argument('--all', action='store_true', help='Restore all 51 checkpoints and diagnostic inputs')
    p.add_argument('--local', type=Path, help='Read files from a directory of manually downloaded assets')
    p.add_argument('--legacy-v2', action='store_true', help='Only fetch the two old diagnostic inputs used by AgentPEN-v2 tests')
    opt = p.parse_args()
    if opt.legacy_v2:
        if opt.all or opt.checkpoints:
            p.error('--legacy-v2 is a separate archive. Run without --all or --checkpoints.')
        for ds in ('CMIN-US', 'CMIN-CN'):
            path = ROOT / 'AgentPEN-v2' / 'bundles' / (ds + '.npz')
            asset = 'legacy-v2-' + path.name
            sha = json.loads(path.with_suffix('.json').read_text())['data_sha256']
            if ASSETS[asset]['sha256'] != sha:
                raise ValueError(f'Invalid manifest: {asset}')
            if not path.exists():
                fetch(asset, opt.local, legacy_path=path)
            if digest(path) != sha:
                raise ValueError(f'Local file differs from original. Back it up first: {path}')
        print('SHA-256 OK: 2 historical CMIN inputs (diagnostic splits).')
        return
    need = ['data/' + ds + '.npz' for ds in json.loads((H/'paper.json').read_text())]
    for name in need:
        if not present(name):
            fetch(Path(name).name, opt.local)
    if opt.checkpoints or opt.all:
        ckpts = [k for k in EXPECTED if k.startswith('results/') and k.endswith('/best.pt')]
        if not all(present(k) for k in ckpts):
            fetch('joint-checkpoints.zip', opt.local)
        need += ckpts
    if opt.all:
        for key in EXPECTED:
            if key.endswith('.npz') and key.startswith(('memory/', 'retrospective/')):
                if not present(key):
                    fetch('diagnostic-' + key.replace('/', '-')[:-4] + '.zip', opt.local)
        if not all(present(k) for k in EXPECTED if k.endswith(('.pt', '.gz'))):
            fetch('diagnostic-supplements.zip', opt.local)
        need = list(EXPECTED)
    missing = [key for key in need if not present(key)]
    if missing:
        raise FileNotFoundError(str(missing))
    print('SHA-256 OK:', len(need), 'files. See README.md for next steps.')


if __name__ == '__main__':
    main()
