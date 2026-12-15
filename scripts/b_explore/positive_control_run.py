import sys
CWT='/private/tmp/claude-501/s/338313745105/scratchpad/cwt'; S='/private/tmp/claude-501/s/338313745105/scratchpad'
sys.path.insert(0,CWT)
from eval.train import run, load_config
for kind in ('price','text'):
    for m in ('b2','caf'):
        c=load_config(f'{CWT}/configs/exp/{m}.yaml')
        c.update(market='US',seed=0,artifact_root=f'{S}/rep_pc/{kind}',output_root=f'{S}/rep_pc/results',device='cpu',experiment=f'PC_{kind}_{m}')
        run(c); print('done',kind,m,flush=True)
