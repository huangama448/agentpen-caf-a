"""CN exploratory paired replay on 443 validation windows, holding weights fixed."""
import json
from pathlib import Path
from eval.train import model_for,DailyDirectionAuxiliary,torch,seed_everything,binary_metrics
import pandas as pd
import numpy as np
from data.contracts import COLUMNS_C,Q1_COLUMNS

def main():
    seed_everything(0)
    root=Path("results/C_local")
    d=Path("artifacts/CN")
    labels=pd.read_parquet(d/"llm/main/labels.parquet").set_index("hid")
    cols=["SE_P","SE_Q","D"]
    labels=labels.dropna(subset=cols)
    rules=pd.read_csv(root/"reference/probe_auroc_CN.csv").query("selected == True").set_index("target")
    truth=np.stack([(labels[k]>=rules.loc[k,"median"] if rules.loc[k,"op"]==">=" else
                     labels[k]>rules.loc[k,"median"]).astype(np.float32) for k in cols],axis=1)
    ids=pd.read_csv("results/C7/CN_candidates_val.csv").sid
    df=pd.read_parquet(d/"samples.parquet",filters=[("split","=","val")]).set_index("sid").loc[ids]
    assert len(df)==443 and df.index.is_unique
    mask=np.stack(df["mask"]).astype(bool)
    hid=np.stack(df.hids)[mask]
    values=pd.read_parquet(d/"complexity.parquet",columns=["hid"]+COLUMNS_C+Q1_COLUMNS).set_index("hid").loc[hid]
    lookup=json.loads((d/"emb/hid_index.json").read_text(encoding="utf8"))
    vec=np.load(d/"emb/gte.npy",mmap_mode="r")
    def dense(x):
        arr=np.zeros((*mask.shape,x.shape[-1]),np.float32)
        arr[mask]=x
        return torch.from_numpy(arr).cuda()
    features=dict(price=torch.tensor(np.stack(df.price_feat).reshape(-1,5,3),dtype=torch.float32,device="cuda"),
                  mask=torch.from_numpy(mask).cuda(),day_idx=torch.tensor(np.stack(df.day_idx),dtype=torch.long,device="cuda"),
                  embeddings=dense(vec[[lookup[h] for h in hid]]),direction=dense(values[Q1_COLUMNS].values))
    c=values[COLUMNS_C].to_numpy(np.float32)
    c[:,3]/=10
    idx=labels.index.get_indexer(hid)
    matched=idx>=0
    hit=np.zeros_like(mask)
    hit[mask]=matched
    assert hit.any(axis=1).all()
    hybrid=c.copy()
    hybrid[matched,:3]=truth[idx[matched]]
    rows=[]
    result=df[["y"]].copy()
    result["matched"]=hit.sum(1)
    for seed in range(3):
        run=root/"CN"/f"CAF_{seed}"
        model=DailyDirectionAuxiliary(model_for(json.loads((run/"config.json").read_text())))
        model.load_state_dict(torch.load(run/"best.pt",map_location="cpu",weights_only=True)["model"])
        model.cuda().eval()
        for name,table in [("probe",c),("hybrid",hybrid)]:
            with torch.no_grad():
                p=model(**features,complexity=dense(table)).softmax(-1).cpu().numpy()
            if name=="probe":
                original=pd.read_csv(run/"val_predictions.csv").set_index("sid").loc[ids]
                np.testing.assert_allclose(p[:,1],original.p_up,atol=.0001)
            result[f"{name}_{seed}"]=p[:,1]
            rows.append(dict(model=name,seed=seed,**binary_metrics(df.y,p)))
    result.to_csv(root/"CN_443_predictions.csv")
    pd.DataFrame(rows).to_csv(root/"CN_443_metrics.csv",index=False)
    print(pd.DataFrame(rows).groupby("model")[["acc","mcc"]].mean())

if __name__=="__main__":
    main()
