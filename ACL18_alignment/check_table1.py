"""Match the rounded StockNet Table 1 entries to feasible binary confusion matrices.
Source https://aclanthology.org/P18-1183.pdf pp.1977 (Table 1), 1971–72 (section 3).
This is an arithmetic compatibility check, not a reconstruction of per-row predictions.
"""
from math import sqrt
from pathlib import Path
import csv
import sys

TABLE = [
    ('RAND',50.89,-0.002266),
    ('ARIMA',51.39,-0.020588),
    ('RANDFOREST',53.08,0.012929),
    ('TSLDA',54.07,0.065382),
    ('HAN',57.64,0.051800),
    ('TECHNICALANALYST',54.96,0.016456),
    ('FUNDAMENTALANALYST',58.23,0.071704),
    ('INDEPENDENTANALYST',57.54,0.036610),
    ('DISCRIMINATIVEANALYST',56.15,0.056493),
    ('HEDGEFUNDANALYST',58.23,0.080796)
]

def correct_for(n,acc):
    # For n <= 3720 at most one integer correct count fits a percent rounded to 2 decimals.
    i=round(n*acc/100)
    return i if abs(100*i/n-acc)<=0.005000000001 else None

def possible(n,pos,acc,mcc):
    correct=correct_for(n,acc)
    if correct is None:
        return []
    out=[]
    for tp in range(max(0, correct-(n-pos)), min(pos,correct)+1):
        tn=correct-tp
        fp=n-pos-tn
        fn=pos-tp
        denom=sqrt(pos*(n-pos)*(tp+fp)*(tn+fn))
        if not denom:
            continue
        val=(tp*tn-fp*fn)/denom
        if abs(val-mcc)<=0.0000005000001:
            out.append((tp,fp,tn,fn,100*correct/n,val))
    return out

def main():
    sizes=[n for n in range(1,3721) if all(correct_for(n,acc) is not None for _,acc,_ in TABLE)]
    print('All ten accuracies, allowed N:',sizes)
    h=TABLE[-1]
    configs=[(n,p) for n in sizes for p in range(1,n) if possible(n,p,*h[1:])]
    print('Also match HedgeFundAnalyst MCC (N, positive):',configs)
    print('All metrics across all ten rows:',[(n,p) for n,p in configs if all(possible(n,p,a,m) for _,a,m in TABLE)])
    folder=Path(__file__).resolve().parent
    with (folder/'table1_check.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','paper_acc_pct','paper_mcc','n','positives','n_compatible_matrices','tp','fp','tn','fn','recomputed_acc_pct','recomputed_mcc','correct_if_n3720'])
        for name,acc,mcc in TABLE:
            hits=possible(1008,579,acc,mcc)
            print(name,hits)
            for result in hits or [('',)*6]:
                w.writerow([name,f'{acc:.2f}',f'{mcc:.6f}',1008,579,len(hits),*result,correct_for(3720,acc)])
if __name__=='__main__':
    main()
