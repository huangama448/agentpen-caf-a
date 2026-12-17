"""Run the supplied DataPipe twice in a temporary project, no training, no edits to the source.
Usage: python run_loader.py /path/to/repro (NumPy and PyYAML required).
"""
import sys, csv, os, shutil, tempfile, json, random
from pathlib import Path
from datetime import datetime
from functools import lru_cache
import numpy as np
import yaml
root=Path(sys.argv[1]).resolve()
out=Path(__file__).resolve().parent
rows=list(csv.DictReader((out/'acl18_keys.csv').open()))
expected={r['sid']:r for r in rows if r['strict']=='1'}

# The original loader repeatedly converts the same date strings. Memoize only the parsing.
class Dates:
    strptime=staticmethod(lru_cache(None)(datetime.strptime))

def run():
    with tempfile.TemporaryDirectory() as path:
        home=Path(path)
        source=root/'stocknet_tf115/src'
        (home/'src').mkdir()
        (home/'log').mkdir()
        for fn in ['DataPipe.py','ConfigLoader.py','config.yml']:
            shutil.copy(source/fn,home/'src'/fn)
        (home/'res').symlink_to(root/'stocknet_tf115/res',target_is_directory=True)
        (home/'data').symlink_to(root/'upstream/stocknet-dataset',target_is_directory=True)
        os.chdir(home/'src')
        sys.path.insert(0,str(home/'src'))
        import DataPipe as dp
        dp.datetime=Dates
        results={}
        for mode,msg,word in [('public',30,40),('paper',40,30)]:
            pipe=dp.DataPipe()
            if mode=='public':assert (pipe.max_n_msgs,pipe.max_n_words)==(msg,word)
            pipe.max_n_msgs,pipe.max_n_words=msg,word
            v=pipe.index_token(dp.vocab,key='token')
            ids=pipe.index_token(dp.stock_symbols,key='token',type='stock')
            random.seed(0)
            found={}
            count={}
            for phase in ('test','dev','train'):
                n=0
                for sym in dp.stock_symbols:
                    for d in pipe.sample_gen_from_one_stock(v,ids,sym,phase):
                        sid=sym+'|'+d['main_target_date']
                        assert sid not in found and expected[sid]['split']==phase
                        label=int(np.argmax(d['ys'][-1]))
                        assert label==int(expected[sid]['label'])
                        assert min(d['n_msgs'])>0 and d['msgs'].shape==(d['T'],msg,word)
                        found[sid]=(label,int(d['n_msgs'].sum()),int(d['n_words'].sum()))
                        n+=1
                count[phase]=n
                print(mode,phase,n,flush=True)
            assert found.keys()==expected.keys()
            results[mode]=found
        differences={k for k,r in expected.items() if results['public'][k]!=results['paper'][k]}
        assert differences=={k for k,r in expected.items() if int(r['paper_changes_text'])}
        print('Changed keys or labels: 0, changed text inputs:',len(differences))
        (out/'loader_check.json').write_text(json.dumps(dict(splits=count,total=len(expected),num_text_changes=len(differences),
            changed_label_or_sid=0,public_max_msgs_words=[30,40],paper_max_msgs_words=[40,30]),indent=2))
        os.chdir(out)
if __name__=='__main__':run()
