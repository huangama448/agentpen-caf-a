"""Recompute C-7 scores from validation predictions and check run provenance."""
import json
from pathlib import Path

import pandas as pd
import torch

from eval.metrics import binary_metrics
from eval.train import fingerprint


def main():
    root = Path("results/C7")
    val = pd.read_parquet("artifacts/US/samples.parquet", columns=["sid","split","y"])
    val = val.loc[val.split=="val",["sid","y"]].reset_index(drop=True)
    rows = []
    for seed in range(3):
        for model in ("B2","CAF"):
            folder = root/"US"/f"{model}_{seed}"
            data = json.loads((folder/"metrics.json").read_text())
            meta = json.loads((folder/"meta.json").read_text(encoding="utf8"))
            assert meta["validation_only"] and not meta["synthetic_only"]
            assert set(data["splits"]) == {"val"} and not list(folder.glob("test*"))
            cfg = meta["config"]
            assert cfg["model"]==model and cfg["seed"]==seed
            assert cfg["auxiliary_daily_direction_weight"] == .5 and cfg["learning_rate"] == .0001
            if model=="CAF":
                assert meta["caf_parameter_count"]==681 and "RANDOM_C" in cfg["complexity_file"]
            pred = pd.read_csv(folder/"val_predictions.csv")
            pd.testing.assert_frame_equal(val, pred[["sid","y"]],check_dtype=False)
            scores = binary_metrics(pred.y, pred[["p_down","p_up"]].values)
            assert all(scores[k]==data["splits"]["val"][k] for k in scores)
            ckpt = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
            epochs = [json.loads(line) for line in (folder/"epochs.jsonl").read_text().splitlines()]
            assert ckpt["val_mcc"]==scores["mcc"]==max(e["mcc"] for e in epochs)
            assert ckpt["epoch"]==data["best_epoch"]
            with (folder/"val_attention.jsonl").open(encoding="utf8") as stream:
                assert [json.loads(s)["sid"] for s in stream]==pred.sid.tolist()
            rows.append(dict(seed=seed,model=model,epoch=ckpt["epoch"],epochs_run=len(epochs),**scores))
    df = pd.DataFrame(rows)
    df.to_csv(root/"scores.csv",index=False)
    print(df[["model","seed","epoch","epochs_run","acc","mcc","predicted_up_ratio"]])
    groups = df.groupby("model")[["acc","mcc","predicted_up_ratio"]]
    means, std = groups.mean(), groups.std()
    delta = means.loc["CAF"] - means.loc["B2"]
    report = pd.concat([means.T,std.T.add_suffix("_sd"),delta.rename("delta")],axis=1)
    report["within_b2_sd"] = delta.abs() <= std.loc["B2"]
    report.to_csv(root/"summary.csv")
    print(report.to_string())


if __name__=="__main__":
    main()
