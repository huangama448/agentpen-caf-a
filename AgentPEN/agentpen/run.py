"""Fit, validate, checkpoint and replay. No LLM calls or network use."""

import csv
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Market, Windows
from .model import Config, AgentPEN, objective


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape or not len(p) or not np.isfinite(p).all():
        raise ValueError("Invalid predictions")
    # Ties go to the down/non-increasing class.
    tn, fp, fn, tp = map(int, np.bincount(2 * y + (p > 0.5), minlength=4))
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(
        n=len(y),
        acc=(tn + tp) / len(y),
        mcc=(tp * tn - fp * fn) / den if den else 0.0,
        predicted_up=(tp + fp) / len(y),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
    )


def save_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def loader(market, split, bs, seed):
    return DataLoader(
        Windows(market, split),
        batch_size=bs,
        shuffle=split == "train",
        generator=torch.Generator().manual_seed(seed),
    )


@torch.no_grad()
def score(model, dl, device, draws, seed, output=None):
    """Evaluate in canonical order, streaming evidence for one batch at a time."""
    model.eval()
    torch.manual_seed(seed)
    scores, labels = [], []
    with ExitStack() as files:
        if output:
            f = files.enter_context(
                (output / "predictions.csv").open("w", encoding="utf-8", newline="")
            )
            log = files.enter_context((output / "evidence.jsonl").open("w", encoding="utf-8"))
            writer = csv.writer(f)
            writer.writerow(["ticker", "as_of", "forecast_date", "y", "p_up", "prediction"])
            fields = ("hid", "text", "ticker", "date", "relevance", "duration", "affected")
            data = {k: dl.dataset.market.news[k].to_numpy() for k in fields}
        for price, news, mask, y in dl:
            p, temporal, cross = model.predict(
                price.to(device), news.to(device), mask.to(device), draws
            )
            probabilities = p[:, 1].tolist()
            if output:
                times, weights = temporal.tolist(), cross.cpu().transpose(1, 2).tolist()
                batch = dl.dataset.rows[len(scores) : len(scores) + len(y)]
                for i, (r, prob, label) in enumerate(
                    zip(batch, probabilities, y.tolist(), strict=True)
                ):
                    writer.writerow([r.ticker, r.day, r.next_day, label, prob, int(prob > 0.5)])
                    evidence = [
                        dict(
                            hid=str(data["hid"][idx]),
                            text=str(data["text"][idx]),
                            source=str(data["ticker"][idx]),
                            date=str(data["date"][idx]),
                            relevance=float(data["relevance"][idx]),
                            duration=int(data["duration"][idx]),
                            affected=str(data["affected"][idx]),
                            attention_by_day=weights[i][j],
                        )
                        for j, idx in enumerate(r.selected)
                    ]
                    record = dict(
                        ticker=r.ticker,
                        as_of=r.day,
                        forecast_date=r.next_day,
                        time_weights=times[i],
                        news=evidence,
                    )
                    log.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            scores.extend(probabilities)
            labels.extend(y.tolist())
    return metrics(labels, scores)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def signature(root, annotations, sample_index=None):
    hashes = {
        name: digest(path)
        for name, path in [
            ("prices", root / "prices.parquet"),
            ("news", root / "headlines.parquet"),
            ("scores", annotations or root / "relevance.parquet"),
            ("index", root / "emb/hid_index.json"),
            ("embeddings", root / "emb/gte.npy"),
        ]
    }
    if sample_index is not None:
        hashes["manifest"] = digest(sample_index)
    return hashes


def fit(market, args, seed, dst):
    dst.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train = loader(market, "train", args.batch_size, seed)
    val = loader(market, "val", args.batch_size, seed)
    cfg = Config(
        heads=args.heads,
        residual=args.residual,
        history_posterior=not args.prior_only,
        final_prior=args.final_prior,
    )
    model = AgentPEN(cfg).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, stale, step = -math.inf, 0, 0
    epochs = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        torch.manual_seed(seed + epoch)
        total = np.zeros(3)
        for price, news, mask, y in train:
            target = y.to(args.device)
            opt.zero_grad(set_to_none=True)
            output = model(
                price.to(args.device), news.to(args.device), mask.to(args.device), target=target
            )
            loss, terms = objective(output, target, step)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite ELBO at {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 15.0, error_if_nonfinite=True)
            opt.step()
            total += len(y) * np.array([loss.item(), terms["main_ce"].item(), terms["kl"].item()])
            step += 1
        valid = score(model, val, args.device, args.draws, seed)
        train_loss, ce, kl = total / len(train.dataset)
        epochs.append(
            dict(
                epoch=epoch,
                step=step,
                beta=terms["beta"],
                loss=train_loss,
                main_ce=ce,
                kl=kl,
                val=valid,
            )
        )
        save_json(dst / "epochs.json", epochs)
        print(
            f"seed {seed} epoch {epoch:02d} beta {terms['beta']:.3f} "
            f"loss {train_loss:.5f} val ACC {valid['acc']:.4f} MCC {valid['mcc']:.4f}",
            flush=True,
        )
        if valid["mcc"] > best:
            best, stale = valid["mcc"], 0
            torch.save(
                dict(
                    state=model.state_dict(),
                    epoch=epoch,
                    config=vars(cfg),
                    seed=seed,
                    draws=args.draws,
                ),
                dst / "best.pt",
            )
        else:
            stale += 1
        if stale >= args.patience:
            break
    return replay(market, dst / "best.pt", dst, args)


def replay(market, checkpoint, dst, args):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = AgentPEN(Config(**saved["config"]))
    model.load_state_dict(saved["state"])
    model.to(args.device)
    seed = saved["seed"]
    split = "val" if args.val_only else "test"
    # Evaluate only after freezing the checkpoint. Validation-only produces no test output.
    result = score(
        model, loader(market, split, args.batch_size, seed), args.device, saved["draws"], seed, dst
    )
    result.update(split=split, best_epoch=saved["epoch"], seed=seed)
    save_json(dst / "metrics.json", result)
    print(result, flush=True)
    return result


def main(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.use_deterministic_algorithms(True)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    options = dict(
        market=args.market,
        k=args.top_k,
        threshold=args.threshold,
        window_only=args.window_only,
        adjust_hilo=args.adjust_hilo,
        only_with_news=args.only_with_news,
        target_scored=args.target_scored,
    )
    hashes = signature(args.root, args.annotations, args.sample_index)
    if args.checkpoint:
        previous = json.loads(
            (args.checkpoint.parent.parent / "run.json").read_text(encoding="utf-8")
        )
        if previous["input_sha256"] != hashes:
            raise ValueError("Data differ from training. Refusing to report this as a replay")
        options = previous["data"]
        args.batch_size = previous["args"]["batch_size"]
    market = Market(args.root, args.annotations, args.sample_index, **options)
    metadata = dict(
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        data=options,
        input_sha256=hashes,
        audit=market.audit,
        torch=str(torch.__version__),
        python=sys.version,
        numpy=np.__version__,
    )
    save_json(args.output / "run.json", metadata)
    print(market.audit, flush=True)
    if args.checkpoint:
        replay(market, args.checkpoint, args.output, args)
        return
    seeds = args.seeds
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Use distinct nonnegative seeds")
    runs = [fit(market, args, seed, args.output / f"seed_{seed}") for seed in seeds]
    summary = {"runs": runs}
    for key in ("acc", "mcc"):
        vals = [r[key] for r in runs]
        summary[key] = dict(
            mean=float(np.mean(vals)),
            sample_sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
        )
    save_json(args.output / "summary.json", summary)
