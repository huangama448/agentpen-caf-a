"""Direct-read compatibility check with supplied StockNet DataPipe, without training.
Run after compare.py and check_dates.py. Imports NumPy and PyYAML; writes no source data.
"""
from pathlib import Path
import tempfile, os, csv, sys, shutil
from datetime import datetime
from functools import lru_cache
from collections import Counter
import numpy as np
root=Path(sys.argv[1]).resolve()
here=Path(__file__).resolve().parent
rs=list(csv.DictReader((here/'public_sample_keys.csv').open()))
expected={r['sid']:r for r in rs if int(r['price_filter']) and int(r['ap_full'])}
class Dates:
    strptime=staticmethod(lru_cache(None)(datetime.strptime))
with tempfile.TemporaryDirectory() as tmp:
    home=Path(tmp)
    (home/'src').mkdir()
    (home/'log').mkdir()
    for f in ('ConfigLoader.py','config.yml','DataPipe.py'):
        shutil.copy(root/'stocknet_tf115/src'/f,home/'src'/f)
    (home/'data').symlink_to(root/'upstream/AgentPEN-US',target_is_directory=True)
    (home/'res').symlink_to(root/'stocknet_tf115/res',target_is_directory=True)
    os.chdir(home/'src')
    sys.path.insert(0,str(home/'src'))
    import DataPipe as dp
    dp.datetime=Dates
    pipe=dp.DataPipe()
    vv=pipe.index_token(dp.vocab,key='token')
    tickers=pipe.index_token(dp.stock_symbols,key='token',type='stock')
    assert vv['UNK']==0
    seen=set()
    output=[]
    for split in ['test','dev','train']:
        c=Counter()
        for symbol in dp.stock_symbols:
            for d in pipe.sample_gen_from_one_stock(vv,tickers,symbol,split):
                sid=symbol+'|'+d['main_target_date']
                assert sid not in seen
                seen.add(sid)
                assert expected[sid]['split']==split
                assert int(np.argmax(d['ys'][-1]))==int(expected[sid]['up'])
                assert np.max(d['n_words'])==1
                c['n']+=1
                c['up']+=int(expected[sid]['up'])
                c['all_unk']+=int(not np.any(d['msgs']))
                c['future_any']+=int(expected[sid]['future_any'])
        print(split,c,flush=True)
        output.append(dict(split=split,**c))
    assert set(expected)==seen
    os.chdir(here)
    with (here/'loader_agentpen.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
