# AI-assisted: ChatGPT/Codex generated report tables and figures from frozen results.
# Validation: raw prediction AUROCs, counts, source hashes and citation keys are checked by audit_member_a.py.
from pathlib import Path
import json,hashlib,sys
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
R=Path(__file__).resolve().parents[1]
O=R/'results/probe_ext';A=R/'report/member_a'
for d in ['tables','figures','provenance']: (A/d).mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def target(t):return {'D':'$D$','flip':'flip','SE_P':r'$\mathrm{SE}_{P}$','SE_Q':r'$\mathrm{SE}_{Q}$'}[t]
def escape(s):
 return str(s).replace('\\',r'\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('#',r'\#')
def table(name,caption,label,header,rows,cols=None,full=False,size=r'\small'):
 env='table*' if full else 'table'
 text=[f'\\begin{{{env}}}[t]',r'\centering',size,r'\setlength{\tabcolsep}{3.5pt}',f'\\caption{{{caption}}}',f'\\label{{{label}}}',f'\\begin{{tabular}}{{{cols or "l"*len(header)}}}',r'\toprule',' & '.join(header)+r' \\',r'\midrule']
 text+=[' & '.join(map(str,row))+r' \\' for row in rows]
 text += [r'\bottomrule',r'\end{tabular}',f'\\end{{{env}}}','']
 (A/'tables'/f'{name}.tex').write_text('\n'.join(text),encoding='utf8')
x=read(O/'probe_ext.json');gate=read(O/'gate.json')
rows=[];details=[]
for m in ['US','CN']:
 for tag,n1,n2 in [('ext',6000,2000),('main',2000,300)]:
  a=gate['alignment'][m]['D'];n=a['train'][tag]+a['val'][tag]
  rows.append([m,'新集' if tag=='ext' else '旧集',n1+n2,n])
  details.append([m,'新集' if tag=='ext' else '旧集',n1,a['train'][tag],n2,a['val'][tag]])
table('a_counts','各目标有效标题数。全部行均用于 flip 和 $\\mathrm{SE}_{P}$，$D$ 与 $\\mathrm{SE}_{Q}$ 共用右列有效数。','tab:a_counts',['市场','集合','全部','$D$/SE$_Q$'],rows,cols='llrr')
table('a_counts_detail','按原日历时期细分的有效数。列名 train/val 沿用原数据标识，不代表本轮用途；SE$_P$/flip 使用全部行，$D$/SE$_Q$ 使用有效行。','tab:a_counts_detail',['市场','集合','train 全部','train 有效','val 全部','val 有效'],details,full=True)
base=[];metrics=[]
for m in ['US','CN']:
 for t in ['D','flip']:
  rec=next(q for q in x['main'] if (q['market'],q['target'],q['layer'],q['subset'])==(m,t,27,'main'))
  f=pd.read_csv(O/f'preds/{m}_{t}_L27_on_{m}.csv',float_precision='round_trip').set_index('hid')
  sr=pd.read_csv(O/f'ablation/surface_{m}_{t}.csv',index_col='hid').loc[f.index]
  gt=pd.read_csv(O/f'ablation/gte_{m}_{t}.csv',index_col='hid',float_precision='round_trip').loc[f.index]
  sv=roc_auc_score(f.y,sr.lr);gv=np.array([roc_auc_score(f.y,gt['mlp'+str(i)]) for i in range(3)])
  gl=roc_auc_score(f.y,gt.lr)
  base.append([m,target(t),len(f),f"{rec['confidence']:.4f}",f'{sv:.4f}',f'{gl:.4f}',f"{gv.mean():.4f}$\\,\\pm\\,${gv.std(ddof=1):.4f}",f"{rec['lr']:.4f}",f"{rec['mlp']:.4f}$\\,\\pm\\,${rec['sd']:.4f}"])
  metrics.append(dict(market=m,target=t,n=len(f),surface=sv,gte_lr=gl,gte_mlp_mean=float(gv.mean()),gte_mlp_sd=float(gv.std(ddof=1)),**{k:rec[k] for k in ['confidence','lr','mlp','sd']}))
table('a_baselines','旧集上的重训比较（AUROC）。MLP 为三个种子的 AUROC 均值 $\\pm$ 样本标准差；D 的 US/CN 实际训练 7934/7993 条，flip 各 8000 条。S5 单列于正文及附录。','tab:a_baselines',['市场','目标','$n$','置信度','S1 LR','GTE LR','GTE MLP','L27 LR','L27 MLP'],base,full=True,size=r'\footnotesize')
(A/'provenance/baseline_numbers.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
retest=[]
for r in x['retest']:
 c=r['comparison'];retest.append([r['market'],target(r['target']),r['n'],f"{r['probe']:.4f}",f"{r['confidence']:.4f}",f"{c['delta']:+.4f}",f"[{c['lo']:+.4f}, {c['hi']:+.4f}]",'显著' if c['lo']>0 else '不显著'])
table('a_retest_full','原探针在新集的独立复验。flip 使用原 D 探针评分；区间为逐项 95\\% 配对区间，不是 Holm 同时区间。','tab:a_retest_full',['市场','目标','$n$','原探针','置信度','$\\Delta$','逐项 95\\% 区间','逐项结论'],retest,full=True,size=r'\footnotesize')
transfer=[]
for r in x['transfer']:
 c=r['comparison'];transfer.append([r['source']+r'$\to$'+r['destination'],target(r['target']),r['model'],r['n'],f"{r['transfer']:.4f}",f"{r['local']:.4f}",f"{c['delta']:+.4f}",f"[{c['lo']:+.4f}, {c['hi']:+.4f}]"])
table('a_transfer_full','固定 L27 的跨市场迁移。差值为迁移减目标市场本地训练，八项逐项区间均低于零；未额外声称经过全家族校正。','tab:a_transfer_full',['迁移','目标','模型','$n$','迁移','本地','$\\Delta$','逐项 95\\% 区间'],transfer,full=True,size=r'\footnotesize')
control=[]
for r in read(O/'ablation/S5_all_seeds_diagnostic.json'):
 control.append([r['market'],target(r['target']),r['seed'],r['n'],f"{r['lr']:.4f}",f"{r['mlp']:.4f}",'是' if r['alarm'] else '否'])
table('a_control_full','S5 的全部预定结果，警报后补齐项作为诊断保存。任一种模型 AUROC 大于 0.55 触发单次警报，三次平均大于 0.53 另行排查；这是登记的流程预警阈值，不是正式显著性检验。','tab:a_control_full',['市场','目标','种子','$n$','LR','MLP','单次警报'],control,full=True)
holm=pd.read_csv(O/'holm.csv')
for sub in ['main','val']:
 parts=[]
 for contrast,desc in [('mlp_lr','MLP--LR'),('lr_base','LR--置信度'),('mlp_base','MLP--置信度')]:
  rows=[]
  for r in holm[(holm.subset==sub)&(holm.contrast==contrast)].itertuples():
   verdict='不显著' if r.global_p>.05 else ('提高' if r.delta>0 else '降低')
   rows.append([r.market,target(r.target),r.layer,f'{r.delta:+.4f}',f'[{r.low:+.4f}, {r.high:+.4f}]',f'{r.p:.6f}',f'{r.global_p:.6f}',f'{r.family_p:.6f}',verdict])
  name=f'a_holm_{sub}_{contrast}'
  table(name,f'Holm 校正，{("旧集主结果" if sub=="main" else "原验证子集")}，{desc}。Holm 72 为正文使用的整体家族，Holm 24 为按比较类型分组的敏感性结果。','tab:'+name,['市场','目标','层','$\\Delta$','原 95\\% 区间','原 $p$','Holm 72','Holm 24','整体结论'],rows,full=True,size=r'\scriptsize')
  parts.append('\\input{report/member_a/tables/'+name+'}')
 (A/'tables'/f'a_holm_{sub}.tex').write_text('\n'.join(parts)+'\n',encoding='utf8')
a5=[]
for m in ['US','CN']:
 r=read(O/f'ablation/top30_{m}.json');a5.append([m,f"{r['threshold']:.8f}",f"{r['lr']:.4f}",f"{r['confidence']:.4f}",'有效扰动' if m=='US' else '标签未变'])
table('a_a5','A5 描述性敏感性结果。两组模型均在各自新集内部选参。','tab:a_a5',['市场','新阈值','LR','置信度','解释'],a5,full=True)
# Case IDs and numeric scores are fixed by the original case-selection rule.
cases=[('US_543479','DoJ Okays T-Mobile /Sprint Merger: Winners & Losers',.622901,.058850,'涨','跌'),('US_284047','GE Bears Go to the Bank and Increase Their Bets',.622901,.165909,'涨','跌'),('CN_294624','机械行业 | 2020中报总结：行业强势回暖，版块业绩分化',.409187,.049446,'涨','不确定'),('CN_414637','创业板十周年：市值增长40倍 153股业绩连涨',.409187,.063859,'涨','不确定')]
rows=[[escape(i),escape(title),f'{d:.6f}',f'{s:.6f}',p+r'$\to$'+q] for i,title,d,s,p,q in cases]
table('a_failure','四条高 D、低探针分数的漏判标题。标题原文保持不变，分数为原 L27 MLP 平均概率。','tab:a_failure',['标题 ID','标题原文','$D$','分数','最大概率类别变化'],rows,cols=r'lp{.48\textwidth}rrl',full=True,size=r'\footnotesize')
rows=[]
for i,title,d,s,p,q in cases:
 if i.startswith('US'):pr='(0.913, 0.043, 0.043)';qr='(0.077, 0.846, 0.077)'
 else:pr='(0.913, 0.043, 0.043)';qr='(0.231, 0.077, 0.692)'
 rows.append([escape(i),f'{d:.6f}',f'{s:.6f}',pr,qr])
table('a_failure_full',r'案例概率，列内依次为涨、跌、不确定。原始概率未四舍五入版本见 failure\_cases 对应源标签。','tab:a_failure_full',['标题 ID','$D$','分数','$P$','$Q$'],rows,full=True)
env=read(O/'ablation/run_manifest.json');server=read(O/'original_env_check/environment_check.json')
rows=[[k,str(server.get(k,'见配置')),str(env.get(k,'见配置'))] for k in ['python','torch','sklearn','numpy','pandas']]
table('a_environment','原环境复核与本地新增对照的软件版本。原环境 pandas 版本另见原 config.json；此处未记录项不推断。','tab:a_environment',['组件','原环境复核','本地新增对照'],rows,full=True)
# Plot from frozen learning records, never synthesize missing points.
font=Path('C:/Windows/Fonts/msyh.ttc')
if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.unicode_minus':False})
fig,axes=plt.subplots(2,2,figsize=(7.1,4.4),layout='constrained')
for ax,(m,t) in zip(axes.flat,[(m,t) for m in ['US','CN'] for t in ['D','flip']]):
 rows=[r for r in x['learning'] if r['market']==m and r['target']==t];assert len(rows)==6
 for key,color,marker,label in [('lr','#356A90','o','LR'),('mlp','#B95B3D','s','MLP')]:
  ax.errorbar([r['actual'] for r in rows],[r[key] for r in rows],yerr=[r[key+'_sd'] or 0 for r in rows],color=color,marker=marker,markersize=3,capsize=2,linewidth=1.2,label=label)
 ax.axhline(rows[0]['confidence'],color='#70757D',ls='--',linewidth=1,label='置信度')
 ax.set_xscale('log',base=2);ax.set_xticks([250,500,1000,2000,4000,8000],['250','500','1k','2k','4k','全量']);ax.set_ylim(.72,.955)
 ax.set_title(m+' / '+t,loc='left',fontweight='bold',fontsize=10)
 ax.set_xlabel('实际训练标题数（对数轴）');ax.set_ylabel('旧集 AUROC');ax.grid(axis='y',alpha=.15)
axes[0,0].legend(frameon=False,loc='lower right',fontsize=8)
for ext in ['pdf','png']:fig.savefig(A/'figures'/('a_learning.'+ext),dpi=220,bbox_inches='tight')
plt.close(fig)
(A/'figures/a_learning_float.tex').write_text(r'''\begin{figure*}[t]
\centering
\includegraphics[width=.94\textwidth]{report/member_a/figures/a_learning.pdf}
\caption{L27 学习曲线，旧集评估。误差线为三次抽样及相应初始化的样本标准差；全量 MLP 复用三种子，LR 为单一确定性结果。D 全量实际为 US 7934、CN 7993 条，flip 各 8000 条。曲线不证明最优标注预算。}
\label{fig:a_learning}
\end{figure*}
''',encoding='utf8')
sources=[p for p in O.rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.md','.parquet']]
manifest={str(p.relative_to(R)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
(A/'provenance/result_sources_sha256.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
canonical={str(p.relative_to(R)).replace('\\','/'):hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n') if p.suffix in ['.json','.csv','.md'] else p.read_bytes()).hexdigest() for p in sources}
(A/'provenance/result_sources_canonical_sha256.json').write_text(json.dumps(canonical,indent=2),encoding='utf8')
print('Generated tables and figure from',len(sources),'frozen result files')
