"""StockNet DataPipe 的样本规则（yumoxu/stocknet-code src/DataPipe.py）在任意数据上的计数复刻。
price: {ticker: [(date, mv)]}，news_days: {ticker: set(date)}，splits: [(name,start,end)]（左闭右开）"""
from datetime import date, timedelta
import bisect
def gen(price, news_days, splits, max_n_days=5, require_all=True, thr=True):
    out=[]
    for s,rows in price.items():
        rows=sorted(rows); ds=[d for d,_ in rows]; mv=dict(rows); nd=news_days.get(s,set())
        for name,a,b in splits:
            for T in ds:
                if not (a<=T<b): continue
                m=mv[T]
                if thr and -0.005<=m<0.0055: continue
                dmin=T-timedelta(days=max_n_days-1)
                i=bisect.bisect_left(ds,T)
                lag=[d for d in ds[:i] if dmin<=d<T]
                j=bisect.bisect_left(ds,dmin)
                if j==0: continue          # 需要窗口前再多一个交易日
                ts=lag+[T]
                got=[0]*len(ts)
                d=T-timedelta(days=1)
                while d>=T-timedelta(days=max_n_days):
                    if d in nd:
                        for k,t in enumerate(ts):
                            if d<t: got[k]+=1; break
                    d-=timedelta(days=1)
                if require_all and min(got)==0: continue
                out.append((s,T,name,int(m>1e-7)))
    return out
