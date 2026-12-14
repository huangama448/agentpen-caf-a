import os, pandas as pd, yfinance as yf
D="/private/tmp/claude-501/s/338313745105/scratchpad/maec_dl/maec/MAEC_Dataset"
tk=sorted({f.split("_",1)[1] for f in os.listdir(D)})+["SPY"]
out=[]
for i in range(0,len(tk),100):
    b=[t.replace(".","-") for t in tk[i:i+100]]
    df=yf.download(b,start="2014-06-01",end="2019-03-01",auto_adjust=True,progress=False,threads=True)["Close"]
    out.append(df)
px=pd.concat(out,axis=1)
px.to_parquet("/private/tmp/claude-501/s/338313745105/scratchpad/maec_px/close.parquet")
ok=px.notna().sum()>100
print("tickers",len(tk),"有价格",int(ok.sum()))
