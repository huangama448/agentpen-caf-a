"""Paired, same-key comparison. LEAKED_ORACLE is deliberately kept apart from valid scoring."""

from pathlib import Path
import json, csv, argparse
import numpy as np
import pandas as pd
from experiment import DS, ARMS, folder


def obj(p):
    return json.loads(p.read_text())


def compare(out):
    metrics = []
    differences = []
    shifts = []
    for ds in DS:
        tables = {}
        for arm in ARMS:
            loc = folder(out, ds, arm)
            f = obj(loc / "fit.json")
            r = obj(loc / "result.json")
            assert f["arm"] == r["arm"] == arm and f["seed"] == 0 and f["epochs"] == 12
            assert r["uses_current_truth_for_retrieval"] == (arm == ARMS[-1])
            tables[arm] = pd.read_csv(loc / "predictions.csv", keep_default_na=False).set_index(
                ["dataset", "ticker", "T", "D", "split", "y"]
            )
            for part in ["dev", "test"]:
                metrics.append(
                    dict(
                        dataset=ds,
                        arm=arm,
                        split=part,
                        seed=0,
                        epoch=f["best"]["epoch"],
                        seconds=f["fit_s"],
                        uses_current_truth_for_retrieval=r["uses_current_truth_for_retrieval"],
                        **r[part]
                    )
                )
        for arm in ARMS[1:]:
            assert tables[arm].index.equals(tables["raw"].index) and tables[arm].index.is_unique
        paired = (
            tables["raw"]
            .add_prefix("raw_")
            .join(tables["history"].add_prefix("history_"), validate="1:1")
            .reset_index()
        )
        paired["gain"] = (paired.history_prediction == paired.y).astype(int) - (
            paired.raw_prediction == paired.y
        ).astype(int)
        differences.append(paired)
        for s, g in paired.groupby("split"):
            shifts.append(
                dict(
                    dataset=ds,
                    split=s,
                    n=len(g),
                    corrected=int((g.gain == 1).sum()),
                    broken=int((g.gain == -1).sum()),
                    changed=int((g.gain != 0).sum()),
                    delta_correct=int(g.gain.sum()),
                    delta_pp=100 * g.gain.mean(),
                )
            )
    df = pd.DataFrame(metrics)
    for leaked, loc in [(False, out), (True, out / "LEAKED_ORACLE")]:
        data = df[df.uses_current_truth_for_retrieval == leaked]
        data.to_csv(loc / "metrics.csv", index=False)
        print(
            data.loc[
                data.split == "test",
                ["dataset", "arm", "epoch", "n", "called_up", "acc", "mcc", "auc"],
            ].to_string(index=False)
        )
    pd.concat(differences).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(shifts).to_csv(out / "changes.csv", index=False)
    print(pd.DataFrame(shifts).query('split=="test"').to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    compare(p.parse_args().out)
