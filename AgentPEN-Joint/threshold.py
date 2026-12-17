"""Sensitivity only. Fix a neutral decision boundary from unlabeled development scores."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, roc_auc_score
import sys

h = Path(__file__).resolve().parent
root = Path(sys.argv[1]) if len(sys.argv) > 1 else h / "results"
records = []
for ds in json.loads((h / "paper.json").read_text()):
    for arm in ("joint", "price", "text", "swapped"):
        f = pd.read_csv(root / ds / arm / "predictions.csv", keep_default_na=False)
        dev = f.loc[f.split.eq("dev"), "p_up"].to_numpy()
        # Do not read dev labels, force no ratio on the held-out set, and retain the original output.
        cut = float(np.median(dev))
        te = f[f.split.eq("test")]
        p = te.p_up.to_numpy()
        y = te.y.to_numpy()
        for policy, c in [("fixed", 0.5), ("dev_median", cut)]:
            call = (p > c).astype(int)
            tn, fp, fn, tp = np.bincount(2 * y + call, minlength=4)
            records.append(
                dict(
                    dataset=ds,
                    arm=arm,
                    policy=policy,
                    cut=c,
                    dev_rate=(dev > c).mean(),
                    n=len(te),
                    up=y.sum(),
                    called_up=call.sum(),
                    rate=call.mean(),
                    acc=(call == y).mean(),
                    mcc=matthews_corrcoef(y, call),
                    auc=roc_auc_score(y, p),
                    sensitivity=tp / (tp + fn),
                    specificity=tn / (tn + fp),
                    tn=tn,
                    fp=fp,
                    fn=fn,
                    tp=tp,
                )
            )
r = pd.DataFrame(records)
r.to_csv(root / "threshold.csv", index=False)
print(
    r[r.arm == "joint"][
        [
            "dataset",
            "policy",
            "cut",
            "called_up",
            "rate",
            "acc",
            "mcc",
            "auc",
            "tn",
            "tp",
        ]
    ]
    .round(5)
    .to_string(index=False)
)
