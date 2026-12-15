"""按登记运行：4 模型 × 3 种子，市场由参数给出。直接调用 C 的 eval/train.py 中的 run()。"""
import sys, json, time
from pathlib import Path
CWT = '/private/tmp/claude-501/s/338313745105/scratchpad/cwt'
REP = '/private/tmp/claude-501/s/338313745105/scratchpad/rep'
sys.path.insert(0, CWT)
from eval.train import run, load_config
M = sys.argv[1]; models = sys.argv[2].split(',') if len(sys.argv) > 2 else ['b2', 'caf', 'b6', 'a6']
seeds = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [0, 1, 2]
for m in models:
    for s in seeds:
        c = load_config(f'{CWT}/configs/exp/{m}.yaml')
        c.update(market=M, seed=s, artifact_root=REP, output_root=f'{REP}/results', device='cpu',
                 experiment=f'APC_{c["experiment"]}', research_status='post-hoc AgentPEN-scale cohort; prereg a1c872b')
        t = time.time(); run(c); print(M, m, s, f'{time.time() - t:.0f}s', flush=True)
