import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
S="/private/tmp/claude-501/s/520510289823/scratchpad"; BV="/private/tmp/claude-501/s/338313745105/scratchpad/bv2"
for m in ("US","CN"):
    lab=pd.read_parquet(f"{BV}/x_{m}/artifacts/{m}/llm/main/labels.parquet"); cx=pd.read_parquet(f"{S}/b15local/artifacts/{m}/complexity.parquet")
    cx["conf_unc"]=1-cx[["p0_up","p0_down","p0_unc"]].max(1)
    x=lab.merge(cx,on="hid"); thr=pd.read_csv(f"{BV}/x_{m}/results/probe_auroc_{m}.csv").query("target=='D' and selected")["median"].iloc[0]
    x["D_bin"]=(x.D>thr+1e-6).astype(int); P=x[["P_up","P_down","P_unc"]].values; Q=x[["Q_up","Q_down","Q_unc"]].values; x["flip"]=(P.argmax(1)!=Q.argmax(1)).astype(int)
    v=x[(x.split=="val")&x.D.notna()].reset_index(drop=True); rng=np.random.default_rng(0)
    for t in ("D_bin","flip"):
        y=v[t].values; a=v.d_hat.values; b=v.conf_unc.values; ds=[]
        for _ in range(2000):
            i=rng.integers(0,len(v),len(v))
            if y[i].min()==y[i].max(): continue
            ds.append(roc_auc_score(y[i],a[i])-roc_auc_score(y[i],b[i]))
        ds=np.array(ds); d=roc_auc_score(y,a)-roc_auc_score(y,b)
        print(m,t,"探针−置信度 ΔAUROC",round(d,3),"95%CI",np.round(np.quantile(ds,[.025,.975]),3),"p",round(2*min((ds<=0).mean(),(ds>=0).mean()),4))
