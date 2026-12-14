"""C-1 unified training: train-only weights, validation-MCC selection, test last."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from data.c_dataset import MarketData
from eval.metrics import binary_metrics, class_weights
from models.baselines import MajorityBaseline, make_model
from models.caf import build_model
from models.c_baselines import FeatureConcat
from models.daily_auxiliary import DailyDirectionAuxiliary

DEFAULTS = dict(market="US", model="CAF", artifact_root="artifacts", output_root="results", seed=0,
                device="auto", batch_size=512, learning_rate=1e-4, weight_decay=1e-5, epochs=60,
                patience=10, num_workers=0, precision="float32", lookback=5, max_headlines=10,
                embedding_dim=1024, hidden_dim=128, num_heads=4, attention_dropout=.1,
                classifier_dropout=.2, selection_metric="mcc", complexity_file="complexity.parquet",
                auxiliary_daily_direction_weight=0.)
NEEDS_COMPLEXITY = {"CAF", "CAF@B3", "B6", "B7", "B6+B7", "B4"}
SAMPLE_FILES = {"B3": "samples_b3.parquet", "CAF@B3": "samples_b3.parquet", "B5": "samples_b5.parquet"}


def load_config(path):
    text = Path(path).read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml
        return yaml.safe_load(text)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def git_info():
    def cmd(*arguments):
        try:
            return subprocess.check_output(["git", "-C", str(ROOT), *arguments], text=True,
                                            encoding="utf-8", stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"commit": cmd("rev-parse", "HEAD"), "branch": cmd("branch", "--show-current"),
            "status": cmd("status", "--porcelain")}


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def model_for(config):
    kwargs = {k: config[k] for k in ("embedding_dim", "hidden_dim", "num_heads", "lookback",
                                    "attention_dropout", "classifier_dropout")}
    name = config["model"].upper()
    if name in {"B1", "B2", "B3", "B5"}:
        return make_model(name, **kwargs)
    backbone = make_model("B2", **kwargs)
    if name in {"CAF", "CAF@B3"}:
        with torch.random.fork_rng(devices=[]):
            return build_model(backbone, config)
    if name in {"B6", "B7", "B6+B7"}:
        with torch.random.fork_rng(devices=[]):
            return FeatureConcat(backbone, use_complexity=name in {"B6", "B6+B7"},
                                 use_direction=name in {"B7", "B6+B7"})
    raise ValueError(f"Unsupported trainable model: {name}")


def inputs(batch, device):
    return {k: batch[k].to(device) for k in ("price", "embeddings", "day_idx", "mask", "complexity", "direction", "time_mask") if k in batch}


def predict(model, loader, device, collect=False):
    model.eval()
    labels, probabilities, records, details = [], [], [], []
    with torch.inference_mode():
        for batch in loader:
            output = model(**inputs(batch, device), return_details=collect)
            logits = output.logits if collect else output
            p = logits.softmax(-1).cpu().numpy()
            labels.append(batch["y"].numpy())
            probabilities.append(p)
            if not collect:
                continue
            for i in range(len(p)):
                sid = batch["sid"][i]
                records.append({"sid": sid, "ticker": batch["ticker"][i], "T": batch["T"][i],
                                "y": int(batch["y"][i]), "p_down": float(p[i, 0]), "p_up": float(p[i, 1]),
                                "prediction": int(p[i].argmax())})
                if output.attention is not None:
                    weights = output.attention[i]
                    if 'time_mask' in batch:
                        steps = batch['time_mask'][i].to(weights.device).bool()
                        mean_attention = weights[:, steps, :].mean((0, 1))
                    else:
                        mean_attention = weights.mean((0, 1))
                    record = {"sid": sid, "hids": json.loads(batch["hids"][i]), "mask": batch["mask"][i].tolist(),
                              "attention": mean_attention.cpu().tolist()}
                    if hasattr(output, "reliability"):
                        record["reliability"] = output.reliability[i].mean(-1).cpu().tolist()
                        record["reading_gate"] = output.reading_gate[i].cpu().tolist()
                    details.append(record)
    return np.concatenate(labels), np.concatenate(probabilities), records, details


def _write_predictions(folder, split, records, attention=()):
    pd.DataFrame(records).to_csv(folder / f"{split}_predictions.csv", index=False)
    with (folder / f"{split}_attention.jsonl").open("w", encoding="utf-8") as handle:
        for item in attention:
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")


def run(config, validation_only=False, smoke=False):
    config = {**DEFAULTS, **copy.deepcopy(config)}
    name = config["model"] = config["model"].upper()
    if name not in NEEDS_COMPLEXITY | {"B0", "B1", "B2", "B3", "B5"}:
        raise ValueError(f"Unknown model {name}")
    expected_sample = SAMPLE_FILES.get(name, "samples.parquet")
    config.setdefault("sample_file", expected_sample)
    auxiliary_weight = float(config["auxiliary_daily_direction_weight"])
    if auxiliary_weight not in (0., .5):
        raise ValueError("Plan section 14 permits daily auxiliary weight 0 or 0.5")
    if not smoke:
        for key, expected in (("epochs", 60), ("patience", 10), ("batch_size", 512), ("precision", "float32")):
            if config[key] != expected:
                raise ValueError(f"Course protocol requires {key}={expected}; use --smoke for functional checks")
        if config["sample_file"] != expected_sample:
            raise ValueError("Model and sample view mismatch")
        if config.get("selection_metric") != "mcc":
            raise ValueError("Checkpoint selection must use validation MCC")
    seed_everything(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if config["device"] == "auto" else torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    directory = resolve(config["artifact_root"]) / config["market"]
    assets = resolve(config.get('asset_root', config['artifact_root'])) / config['market']
    store = MarketData(directory, config["sample_file"], use_news=name not in {"B0", "B1", "B4"},
                       use_complexity=name in NEEDS_COMPLEXITY, complexity_file=config["complexity_file"],
                       shuffle_complexity=config.get("shuffle_complexity", False), seed=int(config["seed"]), smoke=smoke,
                       asset_directory=assets)
    if store.temporal:
        if config.get('sample_variant') != 'US-stocknet-rel8-aligned-v1':
            raise ValueError('Calendar samples require an explicit StockNet variant config')
    elif config.get('sample_variant') == 'US-stocknet-rel8-aligned-v1':
        raise ValueError('StockNet config cannot consume legacy samples')
    train, val = store.split("train"), store.split("val")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    tag = config.get("experiment", name).replace("@", "_")
    folder = resolve(config["output_root"]) / f"{'SMOKE_' if smoke else ''}{stamp}_{config['market']}_{tag}_s{config['seed']}"
    folder.mkdir(parents=True)
    write_json(folder / "config.json", config)
    # JSON is valid YAML 1.2; the copy can also be read without PyYAML.
    write_json(folder / "config.yaml", config)
    dependencies = [assets / "headlines.parquet", directory / config["sample_file"]]
    if name in NEEDS_COMPLEXITY:
        dependencies.append(assets / config["complexity_file"])
    for relative in ("emb/hid_index.json", "emb/gte_meta.json"):
        if (assets / relative).exists():
            dependencies.append(assets / relative)
    meta = {"git": git_info(), "config": config, "python": sys.version, "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "device": str(device), "synthetic_only": bool(smoke), "validation_only": validation_only,
            "data_sha256": {str(p): fingerprint(p) for p in dependencies},
            "model_input_contract": "c=[s_hat_P,s_hat_Q,d_hat,relevance/10],delta=q1; called/source excluded"}
    # A's reviewed integration may be uncommitted; preserve exact executable code.
    meta["source_sha256"] = {p: fingerprint(ROOT / p) for p in (
        "eval/train.py", "eval/metrics.py", "data/c_dataset.py", "data/contracts.py",
        "models/backbone.py", "models/attention.py", "models/baselines.py",
        "models/caf.py", "models/c_baselines.py", "models/daily_auxiliary.py", "models/temporal.py")}
    meta['sample_variant'] = config.get('sample_variant', 'legacy-full-cohort')
    write_json(folder / "meta.json", meta)
    splits = ["val"] if validation_only else ["val", "test"]
    if name == "B0":
        baseline = MajorityBaseline().fit(store.labels[train.rows])
        scores = {}
        for split in splits:
            rows = store.split(split).rows
            frame = store.samples.iloc[rows][["sid", "ticker", "T", "y"]].copy()
            p = baseline.predict_proba(len(rows))
            scores[split] = binary_metrics(frame.y, p)
            frame["p_down"], frame["p_up"], frame["prediction"] = p[:, 0], p[:, 1], p.argmax(1)
            _write_predictions(folder, split, frame.to_dict("records"))
        write_json(folder / "metrics.json", {"splits": scores, "majority_class": baseline.majority_class})
        return folder
    if name == "B4":
        from models.baseline_b4 import predict as b4_predict
        complexity = pd.read_parquet(assets / config["complexity_file"])
        predicted = b4_predict(store.samples, complexity, use_think=False)
        scores = {}
        for split in splits:
            frame = predicted[predicted.split == split].copy().rename(columns={"pred": "prediction"})
            y = store.samples.loc[store.samples.split == split, "sid"]
            if set(frame.sid) != set(y):
                raise ValueError("B4 dropped samples; report a separate cohort instead of using the main table")
            mass = frame.p_up + frame.p_down
            p_up = np.divide(frame.p_up, mass, out=np.full(len(frame), .5), where=mass.to_numpy() > 0)
            p = np.column_stack([1 - p_up, p_up])
            scores[split] = binary_metrics(frame.y, p)
            _write_predictions(folder, split, frame.to_dict("records"))
        write_json(folder / "metrics.json", {"splits": scores, "source": "B's baseline_b4.predict"})
        return folder
    generator = torch.Generator().manual_seed(int(config["seed"]))
    train_loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True, generator=generator, num_workers=config["num_workers"])
    val_loader = DataLoader(val, batch_size=config["batch_size"], num_workers=config["num_workers"])
    cost_model = model_for(config)
    model = (DailyDirectionAuxiliary(cost_model) if auxiliary_weight else cost_model).float().to(device)
    # Reset stochastic training after optional CAF/concat construction consumed RNG.
    seed_everything(int(config["seed"]))
    weights = class_weights(store.labels[train.rows]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    meta.update(class_weights=weights.cpu().tolist(), parameter_count=sum(p.numel() for p in model.parameters()))
    meta["auxiliary_daily_direction_weight"] = auxiliary_weight
    meta["auxiliary_target"] = "sign of each observed daily p_close within [T-4,T]; no future targets" if auxiliary_weight else None
    if auxiliary_weight and store.temporal:
        meta['auxiliary_target'] = 'historical prediction-step return sign; exclude main target day and padding'
    meta["auxiliary_head_parameters"] = sum(p.numel() for p in model.daily_head.parameters()) if auxiliary_weight else 0
    if name in {"CAF", "CAF@B3"}:
        meta["caf_parameter_count"] = sum(p.numel() for key, p in cost_model.named_parameters()
                                          if key.startswith(("reliability_mlp.", "reading_gate.", "direction_projection.")))
    write_json(folder / "meta.json", meta)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    best, stale, epoch_seconds = -float("inf"), 0, []
    for epoch in range(1, int(config["epochs"]) + 1):
        started = time.perf_counter()
        model.train()
        loss_sum = count = 0
        primary_loss_sum = auxiliary_loss_sum = 0.
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch_inputs = inputs(batch, device)
            primary_loss = criterion(model(**batch_inputs), batch["y"].to(device))
            auxiliary_loss = (model.auxiliary_loss(batch_inputs['price'],
                                **{k: batch[k].to(device) for k in ('auxiliary_y', 'auxiliary_mask') if k in batch})
                              if auxiliary_weight else None)
            loss = primary_loss + auxiliary_weight * auxiliary_loss if auxiliary_loss is not None else primary_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            n = len(batch["y"])
            loss_sum += float(loss.detach()) * n
            primary_loss_sum += float(primary_loss.detach()) * n
            auxiliary_loss_sum += float(auxiliary_loss.detach()) * n if auxiliary_loss is not None else 0.
            count += n
        labels, p, _, _ = predict(model, val_loader, device)
        validation = binary_metrics(labels, p)
        seconds = time.perf_counter() - started
        epoch_seconds.append(seconds)
        with (folder / "epochs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"epoch": epoch, "train_loss": loss_sum / count,
                                     "train_primary_loss": primary_loss_sum / count,
                                     "train_auxiliary_loss": auxiliary_loss_sum / count,
                                     "seconds": seconds, **validation}) + "\n")
        print(f"{name}/{config['market']} epoch={epoch} val_MCC={validation['mcc']:.5f} up={validation['predicted_up_ratio']:.3f}"
              + (" DEGENERATE" if validation["degenerate_warning"] else ""), flush=True)
        if validation["mcc"] > best:
            best, stale = validation["mcc"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_mcc": best}, folder / "best.pt")
        else:
            stale += 1
        if stale >= config["patience"]:
            break
    checkpoint = torch.load(folder / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    results = {"best_epoch": checkpoint["epoch"], "epochs_run": len(epoch_seconds), "splits": {}}
    # The test split is only evaluated after the checkpoint is fixed.
    for split in splits:
        loader = val_loader if split == "val" else DataLoader(store.split(split), batch_size=config["batch_size"], num_workers=config["num_workers"])
        started = time.perf_counter()
        labels, p, records, attention = predict(model, loader, device, collect=True)
        results["splits"][split] = binary_metrics(labels, p)
        results["splits"][split]["batch_eval_ms_per_sample"] = (time.perf_counter() - started) * 1000 / len(labels)
        _write_predictions(folder, split, records, attention)
    meta["epoch_seconds_mean"] = float(np.mean(epoch_seconds))
    meta["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    write_json(folder / "meta.json", meta)
    write_json(folder / "metrics.json", results)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/exp/caf.yaml")
    parser.add_argument("--market", choices=["US", "CN"])
    parser.add_argument("--seed", type=int, choices=[0, 1, 2])
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--learning-rate", type=float, choices=[1e-4, 3e-4])
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    for key in ("market", "seed", "device", "artifact_root", "learning_rate"):
        value = getattr(args, key)
        if value is not None:
            config[key] = str(value) if isinstance(value, Path) else value
    print(run(config, args.validation_only, args.smoke))


if __name__ == "__main__":
    main()
