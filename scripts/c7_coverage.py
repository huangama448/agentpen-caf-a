"""Audit B v2 coverage by headline split and by A window. No test labels needed."""
from pathlib import Path
import pandas as pd
import numpy as np
import json

def main():
    out = Path("results/C7")
    report = {}
    for market in ("US","CN"):
        root = Path("artifacts")/market
        labels = pd.read_parquet(root/"llm/main/labels.parquet")
        c = pd.read_parquet(root/"complexity.parquet", columns=["hid","source","called"])
        true = set(c.loc[c.source=="true","hid"])
        assert labels.hid.is_unique and true == set(labels.hid)
        complete = set(labels.dropna(subset=["SE_P","SE_Q","D"]).hid)
        df = pd.read_parquet(root/"samples.parquet",columns=["sid","split","hids","T","ticker"])
        ids = np.stack(df.hids)
        matched = pd.Index(list(complete)).get_indexer(ids.ravel()).reshape(ids.shape)>=0
        any_true = matched.any(1)
        all_true = (matched | (ids=="")).all(1) & any_true
        stats = dict(true=labels.split.value_counts().to_dict(),complete=len(complete),
                     called=int(c.called.sum()),truncation=float(labels.truncated_rate.mean()))
        for split in ["train","val","test"]:
            mask = df.split.eq(split).to_numpy()
            subset = df.loc[mask & any_true,["sid","ticker","T"]].copy()
            stats[split] = dict(n=int(mask.sum()),any_complete=len(subset),all_complete=int((mask & all_true).sum()))
            if market=="CN":
                subset["all_complete"]=all_true[mask & any_true]
                subset.to_csv(out/f"CN_candidates_{split}.csv",index=False)
                if split=="test":
                    print(subset.head(),ids[mask & any_true][matched[mask & any_true]][:10])
        report[market]=stats
        print(market,stats,flush=True)
    (out/"coverage.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
