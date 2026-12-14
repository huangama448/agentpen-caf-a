"""Member-A integration runner, independently usable until C supplies eval/train.py.

Formal paper experiments never use temporary data or fabricated GTE/LLM values.
Validation-only runs do not construct/read the test loader or produce test scores.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from data.build_dataset import write_json
from data.loader import StockDataset
from eval.metrics_a import binary_metrics, class_weights
from models.baselines import MajorityBaseline, make_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def device_for(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(requested)


def git_info() -> dict:
    def command(*args):
        try:
            return subprocess.check_output(["git", "-C", str(ROOT), *args], stderr=subprocess.DEVNULL,
                                            text=True, encoding="utf-8").strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = command("status", "--porcelain")
    return {"commit": command("rev-parse", "HEAD"), "branch": command("branch", "--show-current"),
            "dirty": bool(status), "status": status}


def fingerprint_files(paths: list[Path]) -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}


def batch_inputs(batch: dict, device: torch.device) -> dict:
    keys = ("price", "embeddings", "day_idx", "mask", "complexity", "direction", "called")
    return {k: batch[k].to(device) for k in keys if k in batch}


def load_caf_factory(path: str):
    module, separator, function = path.partition(":")
    if not separator:
        raise ValueError("caf_factory must have form models.caf:build_model")
    try:
        factory = getattr(importlib.import_module(module), function)
    except (ModuleNotFoundError, AttributeError) as error:
        raise RuntimeError("CAF@B3 is waiting for C's real module/factory; no substitute CAF is used") from error
    return factory


def predict(model: nn.Module, loader: DataLoader, device: torch.device,
            export_attention: bool = False) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    model.eval()
    labels, probabilities, records = [], [], []
    with torch.no_grad():
        for batch in loader:
            output = model(**batch_inputs(batch, device), return_details=export_attention)
            logits = output.logits if export_attention else output
            probs = logits.softmax(-1).cpu().numpy()
            labels.extend(batch["y"].tolist())
            probabilities.extend(probs)
            for index in range(len(probs)):
                record = {"sid": batch["sid"][index], "ticker": batch["ticker"][index],
                          "T": batch["T"][index], "y": int(batch["y"][index]),
                          "p_down": float(probs[index, 0]), "p_up": float(probs[index, 1]),
                          "prediction": int(probs[index].argmax())}
                if export_attention and output.attention is not None:
                    # Preserve original top-10 positions; match hids through sid.
                    record["attention"] = output.attention[index].mean((0, 1)).cpu().tolist()
                records.append(record)
    return np.asarray(labels), np.asarray(probabilities), records


def run(config: dict, validation_only: bool = False, smoke: bool = False) -> Path:
    config = copy.deepcopy(config)
    name = str(config["model"]).upper()
    if name not in {"B0", "B1", "B2", "B3", "B5", "CAF@B3"}:
        raise ValueError("A's runner handles B0/B1/B2/B3/B5 and C-supplied CAF@B3")
    caf_factory = load_caf_factory(config.get("caf_factory", "models.caf:build_model")) if name == "CAF@B3" else None
    if not smoke:
        if int(config["epochs"]) != 60 or int(config["patience"]) != 10 or int(config["batch_size"]) != 512:
            raise ValueError("Scheme requires max epochs=60, patience=10 and batch=512")
        if "tmp" in str(config["sample_file"]):
            raise ValueError("Temporary samples are for --smoke only, not formal experiments")
        if config["precision"] != "float32":
            raise ValueError("Scheme requires float32")
    seed_everything(int(config["seed"]))
    device = device_for(config.get("device", "auto"))
    market_dir = resolve_path(config["artifact_root"]) / config["market"]
    if not smoke and (market_dir / "SYNTHETIC_ONLY.json").exists():
        raise ValueError("Synthetic fixture workspace cannot be used for a formal experiment")
    use_news = name not in {"B0", "B1"}
    datasets = {split: StockDataset(market_dir, split, config["sample_file"], use_news, use_complexity=name == "CAF@B3")
                for split in ("train", "val")}
    if not validation_only:
        datasets["test"] = StockDataset(market_dir, "test", config["sample_file"], use_news, use_complexity=name == "CAF@B3")
    sample_keys = {"B3": "samples_b3.parquet", "B5": "samples_b5.parquet", "CAF@B3": "samples_b3.parquet"}
    if not smoke and config["sample_file"] != sample_keys.get(name, "samples.parquet"):
        raise ValueError("Model/sample file mismatch; use the prescribed data view")
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = resolve_path(config["output_root"]) / f"{'SMOKE_' if smoke else ''}{tag}_{config['market']}_{name}_s{config['seed']}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    meta = {"config": config, "git": git_info(), "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "smoke_only": smoke, "validation_only": validation_only,
            "protocol": "AgentPEN-Lite simplified reproduction; course plan 2026-12-09; shared handwritten attention",
            "data_fingerprints": fingerprint_files([market_dir / config["sample_file"], market_dir / "headlines.parquet",
                                                    market_dir / "emb/hid_index.json"])}
    write_json(folder / "meta.json", meta)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if name == "B0":
        model = MajorityBaseline().fit(datasets["train"].frame.y.to_numpy())
        metrics = {}
        for split, dataset in datasets.items():
            if split == "train":
                continue
            probs = model.predict_proba(len(dataset))
            metrics[split] = binary_metrics(dataset.frame.y, probs)
            frame = dataset.frame[["sid", "ticker", "T", "y"]].copy()
            frame["p_down"], frame["p_up"] = probs[:, 0], probs[:, 1]
            frame["prediction"] = probs.argmax(1)
            frame.to_csv(folder / f"{split}_predictions.csv", index=False)
        metrics["majority_class"] = model.majority_class
        write_json(folder / "metrics.json", metrics)
        return folder

    generator = torch.Generator().manual_seed(int(config["seed"]))
    loaders = {split: DataLoader(dataset, batch_size=int(config["batch_size"]), shuffle=split == "train",
                                 num_workers=int(config.get("num_workers", 0)),
                                 generator=generator if split == "train" else None)
               for split, dataset in datasets.items()}
    model_kwargs = {k: config[k] for k in ("embedding_dim", "hidden_dim", "num_heads", "lookback",
                                          "attention_dropout", "classifier_dropout")}
    backbone = make_model("B3" if name == "CAF@B3" else name, **model_kwargs)
    model = (caf_factory(backbone=backbone, config=config) if caf_factory else backbone).float().to(device)
    weights = class_weights(datasets["train"].frame.y).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]),
                                 weight_decay=float(config["weight_decay"]))
    meta["class_weights"] = weights.cpu().tolist()
    meta["parameter_count"] = sum(p.numel() for p in model.parameters())
    write_json(folder / "meta.json", meta)
    best_mcc, stale, history, best_epoch = -float("inf"), 0, [], None
    for epoch in range(1, int(config["epochs"]) + 1):
        started = time.perf_counter()
        model.train()
        loss_sum, observations = 0.0, 0
        for batch in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch_inputs(batch, device))
            loss = criterion(logits, batch["y"].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss; stop, do not report scores")
            loss.backward()
            optimizer.step()
            n = len(batch["y"])
            loss_sum += float(loss.detach()) * n
            observations += n
        labels, probs, _ = predict(model, loaders["val"], device)
        validation = binary_metrics(labels, probs)
        record = {"epoch": epoch, "train_loss": loss_sum / observations,
                  "seconds": time.perf_counter() - started, **validation}
        history.append(record)
        with (folder / "epochs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        prefix = "\033[31mDEGENERATE\033[0m " if validation["degenerate_warning"] else ""
        print(f"{prefix}{name}/{config['market']} seed={config['seed']} epoch={epoch} "
              f"val_mcc={validation['mcc']:.5f} val_acc={validation['acc']:.5f} "
              f"up_ratio={validation['predicted_up_ratio']:.3f}", flush=True)
        if validation["mcc"] > best_mcc:
            best_mcc, stale, best_epoch = validation["mcc"], 0, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_mcc": best_mcc,
                        "config": config}, folder / "best.pt")
        else:
            stale += 1
        if stale >= int(config["patience"]):
            break
    checkpoint = torch.load(folder / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    metrics = {"best_epoch": best_epoch, "epochs_run": len(history), "splits": {}}
    for split in ("val", "test"):
        if split not in loaders:
            continue
        labels, probs, records = predict(model, loaders[split], device, export_attention=True)
        metrics["splits"][split] = binary_metrics(labels, probs)
        # Lists go to separate JSONL to keep the prediction CSV easy to read.
        with (folder / f"{split}_attention.jsonl").open("w", encoding="utf-8") as handle:
            for record in records:
                if "attention" in record:
                    handle.write(json.dumps({"sid": record["sid"], "attention": record.pop("attention")}) + "\n")
        pd.DataFrame(records).to_csv(folder / f"{split}_predictions.csv", index=False)
    meta["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    meta["epoch_seconds_mean"] = float(np.mean([r["seconds"] for r in history]))
    write_json(folder / "meta.json", meta)
    write_json(folder / "metrics.json", metrics)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--market", choices=["US", "CN"])
    parser.add_argument("--model", choices=["B0", "B1", "B2", "B3", "B5"])
    parser.add_argument("--seed", type=int, choices=[0, 1, 2])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for key in ("market", "model", "seed", "device"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    config["sample_file"] = {"B3": "samples_b3.parquet", "B5": "samples_b5.parquet"}.get(config["model"], "samples.parquet")
    print(run(config, args.validation_only))


if __name__ == "__main__":
    main()
