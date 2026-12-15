import os,sys,time,json,subprocess,zipfile,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'results/probe_ext';W=R.parent;C=O/'ablation'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(R),*map(str,args)],text=True,encoding='utf8').strip()
def say(*x):print(time.strftime('%H:%M:%S'),*x,flush=True)
if __name__=='__main__':
 log=W/'control_completion.log'
 for i in range(2160):
  text=log.read_text(encoding='utf8',errors='replace')
  if 'Traceback' in text:raise RuntimeError('See control_completion.log')
  if 'DIAGNOSTIC COMPLETE;' in text:break
  if i%6==0:say('waiting',len(read(C/'S5_all_seeds_diagnostic.json')) if (C/'S5_all_seeds_diagnostic.json').exists() else 0,'/12 controls')
  time.sleep(10)
 else:raise TimeoutError('Control diagnostic did not finish')
 for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
 import probe_ablation as b
 import joblib
 from threadpoolctl import threadpool_limits
 from check_ablation_handoff import validate
 b.F=W/'for_A';b.P=R.parent.parent
 original=b.GridSearchCV
 def parallel(*a,**kw):return original(*a,**kw,n_jobs=3)
 b.GridSearchCV=parallel
 for m in ['US','CN']:
  say('optional A5',m)
  with joblib.parallel_backend('threading'),threadpool_limits(limits=1,user_api='blas'):b.hidden(m,'A5')
 b.tables()
 table=O/'table_baselines.md'
 with table.open('a',encoding='utf8') as f:f.write('\nA5 中 CN 的 70 分位 D 与原阈值相同，所以标签没有改变，不能构成有效敏感性检验。US 并列值导致实际正例占比约 28.5%，CN 约 28.1%，均不通过随机打破并列强制凑足 30%。\n')
 meta=validate(True)
 controls=read(C/'S5_all_seeds_diagnostic.json')
 lines=['# A 当前任务交付状态','','A1、S1、S3、A6、A7 已完成，S5 的全部预定结果已补齐用于异常诊断，控制未通过。A5 已补做，仅 US 构成有效阈值扰动。尚未推送 GitHub。','','## S5 逐组汇总','','|市场|目标|LR 平均|MLP 平均|触发单种子警报数|','|---|---|---|---|---|']
 for m in ['US','CN']:
  for t in ['D','flip']:
   a=[x for x in controls if x['market']==m and x['target']==t]
   lines.append(f"|{m}|{t}|{sum(x['lr'] for x in a)/3:.4f}|{sum(x['mlp'] for x in a)/3:.4f}|{sum(x['alarm'] for x in a)}|")
 lines+=['','原始警报按方案暂停后，检查了训练测试 ID、向量、标签打乱、随机初始化以及测试标签置换。补齐的其他种子和市场均是诊断数据。正向探针对照仍有增量，但 S5 尚不满足原先的通过标准，报告需明确限制。不能将未发现直接代码泄漏写为已经排除泄漏。','',f"U1 共 16 份，每份 2300 行。文件验证见 handoff_validation.json。正式交接分支为 a/probe-ext。事前登记提交 bef9e88。S1 的 US Flesch 是登记的近似音节实现，LM 词典版本 1993–2021，297 个不确定词。"]
 (O/'ablation_status.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 prior=R/'docs/A_probe_ablation_message.txt'
 prior.write_text(prior.read_text(encoding='utf8')+'\n\n最新诊断状态见 results/probe_ext/ablation_status.md。S5 12 组预定结果已补齐作为诊断，警报仍保留，控制未通过。A5 已补做，CN 标签与原定义相同，不能作为有效阈值扰动检验。请勿使用早期只完成首组控制的描述覆盖最新表格。\n',encoding='utf8')
 git('add','--','scripts','docs/prereg_probe_ablation.md','docs/A_probe_ablation_message.txt')
 git('add','-f','--','results/probe_ext')
 git('commit','-m','A: archive complete ablation diagnostics and validated U1 handoff')
 bundle=W/'A_probe_ablation.bundle';git('bundle','create',bundle,'a/probe-ext');git('bundle','verify',bundle)
 paths=[R/p for p in git('diff','--name-only','a588370','HEAD').splitlines()];paths=[p for p in paths if p.is_file()]
 files=paths+[bundle,W/'A_U1_scores.zip',W/'A_U1_scores.zip.sha256']
 out=W/'A_probe_ablation_delivery.zip'
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files:z.write(p,p.relative_to(R).as_posix() if p.is_relative_to(R) else p.name)
  z.writestr('SHA256SUMS.txt',''.join(sha(p)+'  '+(p.relative_to(R).as_posix() if p.is_relative_to(R) else p.name)+'\n' for p in files))
 with zipfile.ZipFile(out) as z:assert z.testzip() is None
 out.with_suffix('.zip.sha256').write_text(sha(out)+'  '+out.name+'\n')
 save=W/'probe_ablation_final_status.json';save.write_text(json.dumps(dict(commit=git('rev-parse','HEAD'),status=meta['status'],zip=out.name,sha256=sha(out)),indent=2))
 say('DELIVERY READY',git('rev-parse','HEAD'),sha(out))
