from pathlib import Path
from datetime import datetime
import json,time
p=Path('artifacts/AP_US/llm/main/relevance_raw.jsonl')
print(datetime.now().isoformat(timespec='seconds'))
if p.exists():
    with open(p,'rb') as f:
        n=sum(1 for line in f)
        f.seek(max(0,p.stat().st_size-160000))
        recent=[json.loads(line) for line in f.readlines()[1:-1][-300:]]
    t0=datetime.fromisoformat(Path('scoring_start.txt').read_text().splitlines()[-1]).timestamp()
    print(f'{n} / 213588 ({n/2135.88:.2f}%) elapsed {int(time.time()-t0)}s, updated {int(time.time()-p.stat().st_mtime)}s ago')
    print('Recent parse',sum(x['parsed'] is not None for x in recent),'/',len(recent),'score>=5',sum(x['parsed'] and round(x['parsed']['relevance'])>=5 or False for x in recent))
