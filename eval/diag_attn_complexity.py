"""诊断 5 注意力部分 + 诊断 4：比较 B2 与 CAF 对复述股价标题、各复杂度十分位标题的注意力（C 导出的按 hid 平均注意力）。"""
import re, json, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon, spearmanr
# 用法：python eval/diag_attn_complexity.py <C_attention 解压目录> <输出目录> [项目根目录，默认当前目录]
# 需要 artifacts/{US,CN}/headlines.parquet 和 complexity.parquet
A=sys.argv[1]; OUT=sys.argv[2]; W=sys.argv[3] if len(sys.argv)>3 else "."
PAT={"US":[r"\b(rise|fall|jump|drop|gain|slide|move|climb|sink|soar|plunge|surge|tumble)s?\b.*\d+(\.\d+)?%",
           r"\bStock (Moves|Rises|Falls|Jumps|Drops|Soars|Plunges)\b",
           r"\b(shares?|stock) (are |is )?(up|down|higher|lower)\b.*\d+(\.\d+)?%"],
     "CN":[r"(涨|跌)(停|幅)?.*\d+(\.\d+)?%", r"收(涨|跌)", r"(涨停|跌停)"]}
res={}; rows=[]
for split,m in [("US_test","US"),("US_val","US"),("CN_val","CN")]:
    hl=pd.read_parquet(f"{W}/artifacts/{m}/headlines.parquet",columns=["hid","text"])
    cx=pd.read_parquet(f"{W}/artifacts/{m}/complexity.parquet")
    b=pd.read_parquet(f"{A}/{split}/attn_B2_{m}.parquet").rename(columns={"attn":"b2"})
    c=pd.read_parquet(f"{A}/{split}/attn_CAF_{m}.parquet").rename(columns={"attn":"caf"})
    d=b.merge(c,on="hid").merge(cx,on="hid").merge(hl,on="hid")
    rx=re.compile("|".join(f"(?:{p})" for p in PAT[m]),re.I)
    d["restate"]=d.text.map(lambda t:bool(rx.search(t))); d["diff"]=d.caf-d.b2
    r={"n":len(d),"n_restate":int(d.restate.sum()),
       "wilcoxon_caf_vs_b2_all_p":float(wilcoxon(d.caf,d.b2).pvalue),
       "mean_abs_diff":float(d["diff"].abs().mean()),"mean_b2":float(d.b2.mean())}
    g=d.groupby("restate")[["b2","caf","diff"]].mean()
    r["restate"]={"b2":float(g.loc[True,"b2"]),"caf":float(g.loc[True,"caf"]),"diff":float(g.loc[True,"diff"]),
                  "other_b2":float(g.loc[False,"b2"]),"other_caf":float(g.loc[False,"caf"]),"other_diff":float(g.loc[False,"diff"]),
                  "mwu_diff_p":float(mannwhitneyu(d.loc[d.restate,"diff"],d.loc[~d.restate,"diff"]).pvalue)}
    for col in ["s_hat_P","s_hat_Q","d_hat"]:
        rho,p=spearmanr(d[col],d["diff"]); r[f"spearman_{col}_vs_diff"]=[float(rho),float(p)]
        d["bin"]=pd.qcut(d[col].rank(method="first"),10,labels=False)+1
        t=d.groupby("bin").agg(b2=("b2","mean"),caf=("caf","mean"),diff=("diff","mean"),n=("hid","size")).reset_index()
        t.insert(0,"var",col); t.insert(0,"split",split); rows.append(t)
        top=d[d.bin==10]; r[f"top10_{col}"]={"b2":float(top.b2.mean()),"caf":float(top.caf.mean()),
            "rel_change":float(top.caf.mean()/top.b2.mean()-1),"wilcoxon_p":float(wilcoxon(top.caf,top.b2).pvalue)}
    res[split]=r
pd.concat(rows).to_csv(f"{OUT}/diag_attn_by_complexity.csv",index=False)
json.dump(res,open(f"{OUT}/diag_attn_summary.json","w"),indent=1,ensure_ascii=False)
print(json.dumps(res,indent=1,ensure_ascii=False))
t=pd.concat(rows); print(t[t["var"]=="s_hat_Q"].round(4).to_string(index=False))
