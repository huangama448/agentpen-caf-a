"""Frozen StockNet sensitivity queue. --dry-run never imports model libraries.

C owns B2/CAF/B6/A6/A7 (15 US runs); A's additional views are a separate queue.
Do not use the older cached C collate function: it drops temporal/auxiliary fields.
"""
import argparse
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(owner):
    protocol=json.loads((ROOT/'configs/stocknet_us_v1_protocol.json').read_text(encoding='utf-8'))
    base=json.loads((ROOT/'configs/stocknet_us_v1.json').read_text(encoding='utf-8'))
    for rel,digest in protocol['source_sha256'].items():
        if sha(ROOT/rel)!=digest:
            normalized=hashlib.sha256((ROOT/rel).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            if normalized!=protocol['source_lf_sha256'][rel]:
                raise ValueError('Frozen source mismatch: '+rel)
    for rel,digest in protocol['sample_sha256'].items():
        if sha(ROOT/rel)!=digest: raise ValueError('Frozen samples mismatch: '+rel)
    for rel,digest in protocol['asset_sha256'].items():
        if sha(ROOT/rel)!=digest: raise ValueError('Frozen shared asset mismatch: '+rel)
    jobs=[]
    models=['B2','CAF','B6','A6','A7'] if owner=='C' else ['B0','B1','B3','B5','CAF@B3']
    for label in models:
        for seed in [0,1,2]:
            cfg={**base,'seed':seed,'model':'CAF' if label in {'A6','A7'} else label,
                 'experiment':'SN8_'+label.replace('@','_'),
                 'sample_file':'samples_b3.parquet' if label in {'B3','CAF@B3'} else 'samples_b5.parquet' if label=='B5' else 'samples.parquet'}
            if label=='A6': cfg['shuffle_complexity']=True
            if label=='A7': cfg['complexity_file']='complexity_rho0.parquet'
            jobs.append(cfg)
    return jobs


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--owner',choices=['A','C'],default='C')
    ap.add_argument('--dry-run',action='store_true');args=ap.parse_args()
    jobs=plan(args.owner)
    if args.dry_run:
        print(json.dumps({'owner':args.owner,'runs':len(jobs),'jobs':jobs},indent=2));return
    # Actual training is intentionally separate from handoff creation/verification.
    import sys
    sys.path.insert(0,str(ROOT))
    from eval.train import run
    for cfg in jobs:
        print(run(cfg,validation_only=False,smoke=False),flush=True)


if __name__=='__main__':main()
