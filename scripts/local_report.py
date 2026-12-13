"""Audit independent seeds, SID-paired tests, and export attention for diagnostic 5."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from eval.metrics import binary_metrics, compare_predictions, majority_vote

root=Path("results/C_local")
def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def collect(market,split,names):
    data={}
    rows=[]
    out=root/(market+"_"+split)
    out.mkdir(exist_ok=True)
    for name in names:
        frames=[]
        for seed in range(3):
            d=root/market/f"{name}_{seed}"
            m=read(d/"metrics.json")
            meta=read(d/"meta.json")
            assert meta["gpu"] and meta["config"]["seed"]==seed
            if market=="CN": assert set(m["splits"])=={"val"} and not list(d.glob("test*"))
            frame=pd.read_csv(d/f"{split}_predictions.csv")
            assert frame.sid.is_unique
            scores=binary_metrics(frame.y,frame[["p_down","p_up"]].values)
            assert (frame.prediction.values==frame[["p_down","p_up"]].values.argmax(1)).all()
            assert all(m["splits"][split][k]==v for k,v in scores.items())
            assert len(frame)==(28447 if market=="CN" else 10014 if split=="val" else 14892)
            frames.append(frame)
            rows.append(dict(model=name,seed=seed,best_epoch=m["best_epoch"],**scores))
        data[name]=(frames[0],majority_vote(frames))
    df=pd.DataFrame(rows)
    df.to_csv(out/"seeds.csv",index=False)
    s=df.groupby("model")[["acc","mcc","f1","predicted_up_ratio"]].agg(["mean","std"])
    s.columns=["_".join(c) for c in s.columns]
    if "CAF" in names:
        b=read(root/"reference"/f"B4_{market}_{split}.json")
        assert b["n"]==len(frames[0])
        s.loc["B4",["acc_mean","mcc_mean","f1_mean","predicted_up_ratio_mean"]]=[b[k] for k in ("acc","mcc","f1","up_ratio")]
    s.to_csv(out/"summary.csv")
    print(market,split,s.to_string(),flush=True)
    tests=[]
    pairs=[("B1","B2"),("Zero","B2")] if "Zero" in names else []
    if "CAF" in names:
        pairs.extend((k,"CAF") for k in ["B2","B6","B7","A6","A7"])
    for base,candidate in pairs:
        for i,method in enumerate(["seed0","vote"]):
            tests.append(dict(baseline=base,candidate=candidate,method=method,
                              **compare_predictions(data[base][i],data[candidate][i])))
    pd.DataFrame(tests).to_csv(out/"significance.csv",index=False)
    if "CAF" in names:
        for model in ["B2","CAF"]:
            parts=[]
            for seed in range(3):
                path=root/market/f"{model}_{seed}"/f"{split}_attention.jsonl"
                records=[]
                with path.open(encoding="utf8") as stream:
                    for line in stream:
                        r=json.loads(line)
                        assert abs(sum(r["attention"])-float(any(r["mask"])))<1e-5
                        records.append(r["sid"])
                        parts.extend((h,a) for h,a,v in zip(r["hids"],r["attention"],r["mask"]) if v)
                assert records==data[model][0].sid.tolist()
            attn=pd.DataFrame(parts,columns=["hid","attn"]).groupby("hid",as_index=False).mean()
            assert attn.attn.between(0,1).all()
            attn.to_parquet(out/f"attn_{model}_{market}.parquet",index=False)

if __name__=="__main__":
    main=["B2","B6","B7","CAF","A6","A7"]
    if "controls" in sys.argv:
        collect("US","val",["B1","Zero","B2"])
    else:
        collect("US","val",["B1","Zero"]+main)
        collect("US","test",main)
        collect("CN","val",main)
