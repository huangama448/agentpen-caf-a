import argparse,json,re,hashlib,unicodedata,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.model_selection import StratifiedKFold,GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score as auc
from probe_holm import boot
from types import SimpleNamespace
torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)
B=SimpleNamespace(SEED=2026)
BATCH=256
WDS=[.0001,.001,.01]
ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'results/probe_ext'
D=O/'preds'
CACHE=O/'ablation'
CACHE.mkdir(exist_ok=True)
def sha256_file(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,data):p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def report(*args):print(time.strftime('%T') if False else time.strftime('%H:%M:%S'),*args,flush=True)
def csv(name):return pd.read_csv(D/(name+'.csv'),float_precision='round_trip').set_index('hid',verify_integrity=True)
def old(m,t):return csv(f'{m}_{t}_L27_on_{m}')
def new(m,t):return csv(f'retest_{m}_{t}')
def put(method,m,t,s):
    s=s.reindex(old(m,'flip').index)
    assert len(s)==2300 and s.between(0,1).all()
    s.rename('score').reset_index().to_parquet(D/f'{method}_{t}_{m}.parquet',index=False)
def data(m,t):
    a,b=new(m,t),old(m,'flip')
    assert set(a.index).isdisjoint(b.index) and a.index.tolist()==read(D/f'{m}_{t}_L27.json')['train_ids']
    return a,b,a.index.append(b.index)
def lr(x,y,z,c=None):
    est=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=c or 1.))
    if c is None:
        grid=GridSearchCV(est,{'logisticregression__C':[.01,.1,1.]},cv=StratifiedKFold(5,shuffle=True,random_state=2026),scoring='roc_auc',error_score='raise').fit(x,y)
        est=grid.best_estimator_
    else:est.fit(x,y)
    return est.predict_proba(z)[:,1],est[-1].C
# Same MLP training loop as the preregistered probe
def network(seed,wd):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(dim,256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,1))
    return net,torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=wd),torch.Generator().manual_seed(seed)
def epoch(state,x,y):
    net,opt,gen=state;net.train()
    for i in torch.randperm(len(y),generator=gen).split(BATCH):
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.binary_cross_entropy_with_logits(net(x[i]).flatten(),y[i])
        loss.backward();opt.step()
def predict(state,x):
    with torch.no_grad():return state[0].eval()(x).flatten().sigmoid().numpy()
def tune(x,y,wd,key):
    path=CACHE/f'{key}_wd{wd}.json'
    if path.exists():return read(path)
    folds=[]
    for i,j in StratifiedKFold(5,shuffle=True,random_state=B.SEED).split(x,y):
        sc=StandardScaler()
        for chunk in np.array_split(i,max(1,len(i)//512)):
            sc.partial_fit(x[chunk])
        folds.append((i,j,sc,network(0,wd)))
    hist=[];best=-1.;stop=0
    for ep in range(1,201):
        oof=np.empty(len(y))
        for i,j,sc,state in folds:
            torch.manual_seed(ep)
            net,opt,gen=state;net.train()
            for k in torch.randperm(len(i),generator=gen).split(BATCH):
                index=i[k.numpy()]
                xt=torch.from_numpy(sc.transform(x[index],copy=False))
                yt=torch.tensor(y[index],dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                loss=nn.functional.binary_cross_entropy_with_logits(net(xt).flatten(),yt)
                loss.backward();opt.step()
            oof[j]=predict(state,torch.from_numpy(sc.transform(x[j],copy=False)))
        if ep==1 or ep%5==0: report(key,wd,'epoch',ep)
        val=float(auc(y,oof));hist.append(val)
        if val>best:best=val;stop=ep
        if ep-stop>=10:break
    info=dict(wd=wd,epochs=stop,auroc=best,history=hist)
    save(path,info);print(key,wd,'best',stop,round(best,5),time.strftime('%H:%M:%S'),flush=True)
    return info


def mlps(x,y,z,key,seeds,fix=None):
    global dim
    dim=x.shape[1]
    win=fix or max([tune(x,y,wd,key) for wd in WDS],key=lambda r:r['auroc'])
    sc=StandardScaler()
    for chunk in np.array_split(x,max(1,len(x)//512)):sc.partial_fit(chunk)
    xt=torch.from_numpy(sc.transform(x));yt=torch.tensor(y,dtype=torch.float32)
    test=torch.from_numpy(sc.transform(z))
    out=[]
    for seed in seeds:
        state=network(seed,win['wd'])
        for _ in range(win['epochs']):epoch(state,xt,yt)
        out.append(predict(state,test))
    return np.array(out).T,win
def run(m,t,X,method,rep=None):
    a,b,ids=data(m,t)
    key=f'{method}_{m}_{t}'+('' if rep is None else f'_{rep}')
    path=CACHE/(key+'.csv')
    if path.exists():return pd.read_csv(path,index_col='hid',float_precision='round_trip')
    x,z=np.split(X,[len(a)])
    y=a.y.to_numpy()
    if rep is not None:y=np.random.default_rng(rep).permutation(y)
    report('starting',key,x.shape)
    df=pd.DataFrame(index=b.index)
    df['lr'],c=lr(x,y,z)
    config={'C':c,'shuffle':rep}
    if method!='surface':
        seeds=[0,1,2] if rep is None else [rep]
        scores,win=mlps(x,y,z,key,seeds)
        df[['mlp'+str(i) for i in seeds]]=scores
        config.update(wd=win['wd'],epochs=win['epochs'],seeds=seeds)
    save(CACHE/(key+'.json'),config)
    df.to_csv(path)
    return df
def gte(m):
    folder=P/'artifacts'/m/'emb'
    idx=read(folder/'hid_index.json')
    X=np.load(folder/'gte.npy',mmap_mode='r')
    assert X.shape==(len(idx),1024)
    for t in ('D','flip'):
        a,b,ids=data(m,t)
        ix=[idx[i] for i in ids]
        assert len(set(ix))==len(ids)
        v=X[ix].astype('f')
        assert np.isfinite(v).all()
        f=run(m,t,v,'gte')
        put('gte',m,t,f.filter(like='mlp').mean(axis=1))
        report('done',m,t)
def main():
    global P,F
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',required=True,choices=['S1','S3','S5','A5','A6','A7','report'])
    p.add_argument('--project',type=Path,default=ROOT.parent.parent)
    p.add_argument('--input',type=Path,default=ROOT.parent/'for_A')
    p.add_argument('--market',choices=['US','CN'])
    args=p.parse_args()
    P,F=args.project,args.input
    for m in ([args.market] if args.market else ['US','CN']):
        if args.experiment in ('S5','A5','A6'):hidden(m,args.experiment)
        if args.experiment=='report':return tables()
        if args.experiment=='S3':gte(m)
        if args.experiment=='S1':surface(m)
        if args.experiment=='A7':return cases()


def titles(m,ids):
    h=pd.read_parquet(P/'artifacts'/m/'headlines.parquet',columns=['hid','text'],filters=[('hid','in',list(ids))])
    return h.set_index('hid',verify_integrity=True).loc[ids,'text']
def surface(m):
    if m=='US':
        file=next(F.glob('Loughran*2021.csv'))
        lm=pd.read_csv(file,encoding='latin1',keep_default_na=False)
        words=set(lm.loc[lm.Uncertainty.astype(float)>0,'Word'].str.lower())
        assert len(words)>200
        save(CACHE/'lexicon.json',dict(name=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),terms=len(words),source='https://github.com/Microkiller/Dic/blob/master/'+file.name))
    def feature(s):
        digits=sum(c.isdigit() for c in s)
        if m=='CN':
            return [len(s),digits,sum(unicodedata.category(c).startswith('P') for c in s),len(re.findall('[A-Za-z]',s))/max(1,len(s))]
        tokens=re.findall("[a-z]+(?:['’][a-z]+)*",s.lower())
        n=max(1,len(tokens))
        syl=sum(max(1,len(re.findall('[aeiouy]+',w))-int(w.endswith('e') and not w.endswith('le'))) for w in tokens)
        ns=max(1,len(re.findall(r'[.!?]+(?=\s|$)',s)))
        return [len(tokens),len(s),digits,206.835-1.015*n/ns-84.6*syl/n,sum(w in words for w in tokens)/n]
    for t in ['D','flip']:
        a,b,ids=data(m,t)
        features=np.array([feature(s) for s in titles(m,ids)],dtype='f')
        assert np.isfinite(features).all() and (features.std(0)>0).all()
        f=run(m,t,features,'surface')
        put('surface',m,t,f.lr)
def cases():
    notes={
    'US_543479':'司法部批准合并容易引发利好联想，但标题同时提到赢家和输家。需要先判断目标公司在交易中的角色。',
    'US_284047':'Bears 指看空者。go to the bank 和 increase their bets 有获利及加码的含义，获利者可能恰好持有空头头寸。',
    'CN_294624':'行业回暖与企业业绩分化同时出现。若缺少目标公司的中报信息，难以把行业趋势直接归到个股。',
    'CN_414637':'十年累计市值增长和部分股票业绩上涨缺少对目标公司下一交易日的直接指向。'}
    lines=['# 失败案例 · 高 D 但得分低的标题','','各市场在有效旧集真实 D 最高 10% 中，取 L27 MLP 三种子平均概率最低的两条。P、Q 是各模式概率最高的类别，括号内依次为涨、跌、不确定的概率。解释仅为可能原因，未观察模型内部推理过程。']
    for m in ['US','CN']:
        z=pd.read_parquet(P/'artifacts'/m/'llm/main/labels.parquet').set_index('hid')
        z['score']=old(m,'D').filter(like='mlp').mean(axis=1)
        z=z.dropna(subset=['score','D']).query('n_valid_P>0 and n_valid_Q>0')
        c=z[z.D>=z.D.quantile(.9)].nsmallest(2,'score')
        h=titles(m,c.index)
        for i,r in c.iterrows():
            def mode(k):
                a=[r[k+'_'+w] for w in ['up','down','unc']]
                return ['涨','跌','不确定'][np.argmax(a)]+'（'+'、'.join(f'{v:.3f}' for v in a)+'）'
            lines+=['',f'## {i}','','> '+h[i],'',f'真实 D 为 {r.D:.6f}，探针得分为 {r.score:.6f}。不思考时为{mode("P")}，思考后为{mode("Q")}。','',notes[i]]
    lines+=['','## 共同特征','','前两条都需要辨明谁从事件中受益，后两条需要判断行业或长期信息能否用于个股短期预测。四个案例是有目的选取的极端漏判，无法据此估计各类错误的频率。']
    (O/'failure_cases.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def l27(m):
    meta=F/'MANIFEST.json'
    assert hashlib.sha256(meta.read_bytes()).hexdigest()==read(O/'gate.json')['manifest']
    for name in [m+'_labels.parquet',m+'_hidden_L27.npy']:
        assert hashlib.sha256((F/name).read_bytes()).hexdigest()==read(meta)[name]['sha256']
    labels=pd.read_parquet(F/(m+'_labels.parquet')).reset_index(drop=True)
    X=np.load(F/(m+'_hidden_L27.npy'))
    assert X.shape==(10300,2560) and np.isfinite(X).all()
    z=labels.set_index('hid',verify_integrity=True)
    assert set(z.query("tag=='main'").index)==set(old(m,'flip').index)
    assert set(z.query("tag=='ext'").index)==set(new(m,'flip').index)
    med,op,*_=read(O/'probe_ext.json')['rules'][m]['D']
    assert op=='>'
    flip=np.argmax(z[['P_up','P_down','P_unc']].to_numpy(),1)!=np.argmax(z[['Q_up','Q_down','Q_unc']].to_numpy(),1)
    for t,y in [('flip',pd.Series(flip,index=z.index)),('D',z.D.dropna()>med+1e-6)]:
        expected=pd.concat([new(m,t),old(m,t)]).y
        assert set(y.index)==set(expected.index) and (y.loc[expected.index]==expected).all()
    return z,X.astype('f')
def hidden(m,mode):
    z,X=l27(m)
    for t in (['D'] if mode=='A5' else ['flip','D']):
        a,b,ids=data(m,t)
        v=X[z.index.get_indexer(ids)]
        x,test=np.split(v,[len(a)])
        truth=old(m,t)
        if mode=='A6':
            if t=='flip':
                f=truth.copy()
                put('lr_L27',m,t,f.lr)
                put('mlp_L27',m,t,f.filter(like='mlp').mean(axis=1))
            else:
                folder=O/'original_env_check'
                meta=read(folder/'environment_check.json')
                check=meta['markets'][m]
                assert check['pass_check'] and max(check['max_abs'].values())<1e-5
                for method in ('lr_L27','mlp_L27'):
                    file=folder/f'{method}_D_{m}.parquet'
                    assert sha256_file(file)==dict(line.split('  ',1)[::-1] for line in (folder/'SHA256SUMS.txt').read_text().splitlines())[file.name]
                    f=pd.read_parquet(file).set_index('hid')
                    put(method,m,t,f.score)
        if mode=='S5':
            scores=[]
            for rep in range(3):
                f=run(m,t,v,'shuffle',rep).loc[truth.index]
                pair=[float(auc(truth.y,f[c])) for c in ('lr','mlp'+str(rep))]
                report('S5',m,t,rep,pair)
                if max(pair)>.55:raise RuntimeError('S5 single-seed alarm')
                scores.append(pair)
            if np.mean(scores,axis=0).max()>.53:raise RuntimeError('S5 mean alarm')
        if mode=='A5':
            d=z.loc[a.index,'D']
            q=float(d.quantile(.70))
            mask=b.index.isin(truth.index)
            u=lr(x,(d>q+1e-6).to_numpy(),test[mask])[0]
            te=b.index[mask]
            y=z.loc[te,'D']>q+1e-6
            f=pd.DataFrame(dict(y=y.astype(int),lr=u,confidence=truth.loc[te,'confidence']))
            f.to_csv(CACHE/f'top30_{m}.csv')
            save(CACHE/f'top30_{m}.json',dict(threshold=q,lr=float(auc(y,u)),confidence=float(auc(y,f.confidence))))
        report(mode,m,t,'done')


def tables():
    rows=[];gaps=[];ctl=[];top=[];partial=False;control_alarm=False
    def load(name,ids):
        f=pd.read_csv(CACHE/(name+'.csv'),index_col='hid',float_precision='round_trip')
        assert len(f)==2300 and f.index.is_unique
        return f.loc[ids]
    for m in ['US','CN']:
        for t in ['D','flip']:
            q=old(m,t);i=q.index;y=q.y.to_numpy()
            a=load('surface_'+m+'_'+t,i)
            g=load('gte_'+m+'_'+t,i)
            scores=np.vstack([q.confidence,a.lr,g.lr,g.filter(like='mlp').values.T,q.lr,q.filter(like='mlp').values.T])
            assert np.isfinite(scores).all()
            v=np.array([auc(y,s) for s in scores])
            bs=boot(y,scores)
            keys=[0,1,2,slice(3,6),6,slice(7,10)]
            def mean(k):return np.atleast_2d(bs[k]).mean(0)
            def gap(k,j):
                lo,hi=np.quantile(mean(k)-mean(j),[.025,.975])
                return f'{v[k].mean()-v[j].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]'
            def fmt(k):
                return f'{v[k].mean():.4f}'+(f' ± {v[k].std(ddof=1):.4f}' if isinstance(k,slice) else '')
            controls=['待完成']*2
            if all((CACHE/f'shuffle_{m}_{t}_{r}.csv').exists() for r in range(3)):
                c=[]
                for r in range(3):
                    h=load(f'shuffle_{m}_{t}_{r}',i)
                    c.append([auc(y,h.lr),auc(y,h[f'mlp{r}'])])
                    ctl.append([m,t,r,*[f'{s:.4f}' for s in c[-1]]])
                # Preserve all failed controls after the registered alarm; diagnostic collection only.
                control_alarm = control_alarm or np.max(c)>.55 or np.mean(c,axis=0).max()>.53
                controls=[f'{w.mean():.4f} ± {w.std(ddof=1):.4f}' for w in np.array(c).T]
            else:partial=True
            rows.append([m,t,len(q),*[fmt(k) for k in keys],*controls])
            for name,j in zip(['置信度','S1 表面特征','S3 GTE LR','S3 GTE MLP'],keys[:4]):
                gaps.append([m,t,name,gap(6,j),gap(slice(7,10),j)])
        if (CACHE/f'top30_{m}.json').exists():
            u=read(CACHE/f'top30_{m}.json')
            top.append([m,f"{u['threshold']:.8f}",f"{u['lr']:.4f}",f"{u['confidence']:.4f}"])
    def tab(header,data):
        return ['','|'+header+'|','|'+'---|'*(1+header.count('|'))]+['|'+'|'.join(map(str,row))+'|' for row in data]
    lines=['# 探针与廉价基线的比较'+('（S5 待完成）' if partial else ''),'','新集训练，旧集测试。指标为 AUROC，MLP 列为 3 个种子的平均值 ± 样本标准差。D 仅评估有效标签。S5 每次随机打乱训练标签，按 3 次结果汇总。']
    lines+=tab('市场|目标|测试数|置信度|S1 LR|S3 GTE LR|S3 GTE MLP|L27 LR|L27 MLP|S5 LR|S5 MLP',rows)
    lines+=['','## L27 相对各项基线的增量','','差值为探针减对照，正数表示探针更高。方括号为标题级配对自助法 95% 区间，种子 0，重抽 2000 次，逐项未作多重校正。每次抽样先分别计算各训练种子的 AUROC 再平均。区间包含零即没有显著差异。']
    lines+=tab('市场|目标|对照|L27 LR 增量|L27 MLP 增量',gaps)
    if control_alarm:lines+=['','**S5 触发事前登记警报，控制未通过。上述分数用于保留完整诊断，不能作为排除标签泄漏或证明探针有效的依据。原警报与排查见 control_diagnosis.md。**']
    if ctl:lines+=['','## 附录 · 随机标签控制']+tab('市场|目标|排列种子|LR|MLP',ctl)
    if top:lines+=['','## 附录 · 训练集 D 前 30% 阈值敏感性']+tab('市场|阈值|L27 LR|置信度',top)
    lines+=['','## 解释范围','','主表的 MLP 平均 AUROC 与交给 U1 的平均概率排序是两种统计量。输入来自同市场，时间有重叠。flip 包含无有效思考回复时的回退分布。原始分数只能衡量复杂度或改答的可预测性，不能代表改答正确或股价预测有效。']
    (O/'table_baselines.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(*rows,sep='\n')

