"""Replay one fixed retrospective index through the original AgentPEN network."""

from pathlib import Path
import os, sys, time, json, math, resource, hashlib, statistics, csv, platform, argparse

start = time.perf_counter()
import numpy as np
import torch
from model import AgentPEN, objective


def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def save(f, x):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(f)


def rss():
    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        1,
    )


def scores(y, p):
    assert np.isfinite(p).all()
    a, b, c, d = map(int, np.bincount(y * 2 + (p > 0.5), minlength=4))
    den = math.sqrt((d + b) * (d + c) * (a + b) * (a + c))
    return dict(
        n=len(y),
        acc=(a + d) / len(y),
        mcc=(a * d - b * c) / den if den else 0.0,
        up=int(d + c),
        pred_up=int(b + d),
        tn=a,
        fp=b,
        fn=c,
        tp=d,
        ce=float(-np.log(np.maximum(np.where(y == 1, p, 1 - p), 1e-12)).mean()),
    )


def main(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    s = args.seed
    torch.manual_seed(s)
    root = args.root
    ds = args.dataset
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    meta = json.loads((root / "bundles" / (ds + ".json")).read_text())
    fn = root / "bundles" / (ds + ".npz")
    keys = root / "inputs" / (ds + "_diagnostic_keys.csv")
    assert sha(fn) == meta["bundle_sha256"] and sha(keys) == meta["keys_sha256"]
    with keys.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with np.load(fn, allow_pickle=False) as data:
        price = data["price"]
        idx = data["lookup"]
        table = data["vectors"]
        y = data["y"]
        split = data["split"]
    parts = [np.flatnonzero(split == i) for i in range(3)]
    assert len(rows) == len(y) == meta["matched"]
    assert all(
        r["split"] == ("train", "dev", "test")[i] and int(r["y"]) == v
        for i, v, r in zip(split, y, rows)
    )
    assert np.isfinite(price).all() and idx.min() >= 0 and idx.max() < len(table)
    assert (meta["mode"] == "full") == (len(table) > 1)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = AgentPEN().to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, foreach=False)
    rng = torch.Generator().manual_seed(s)

    def batch(ids):
        look = idx[ids]
        return (
            torch.from_numpy(price[ids]).to(args.device),
            torch.from_numpy(table[look]).to(device=args.device, dtype=torch.float32),
            torch.from_numpy(look != 0).to(args.device),
        )

    @torch.no_grad()
    def evaluate(ids):
        model.eval()
        pred = np.concatenate(
            [
                model.predict(*batch(ids[i : i + args.micro]))[0][:, 1].cpu().numpy()
                for i in range(0, len(ids), args.micro)
            ]
        )
        return scores(y[ids], pred), pred

    log = []
    step = 0
    best = -math.inf
    stale = 0
    best_e = 0
    proc = Path("/proc/cpuinfo")
    cpu = (
        next(
            (
                z.split(":", 1)[-1].strip()
                for z in proc.read_text().splitlines()
                if z.startswith("model name")
            ),
            platform.machine(),
        )
        if proc.exists()
        else platform.machine()
    )
    cg = Path("/sys/fs/cgroup")
    env = {n: (cg / n).read_text().strip() for n in ["memory.max", "cpu.max"] if (cg / n).exists()}
    setup = dict(
        dataset=ds,
        mode=meta["mode"],
        split_sizes=[len(q) for q in parts],
        model_sha256=sha(Path(__file__).parent / "model.py"),
        bundle_sha256=meta["bundle_sha256"],
        keys_sha256=meta["keys_sha256"],
        seed=s,
        batch_size=512,
        micro=args.micro,
        lr=1e-4,
        device=args.device,
        threads=args.threads,
        patience=args.patience,
        max_epochs=args.epochs,
        parameters=sum(p.numel() for p in model.parameters()),
        host=cpu,
        limits=env,
        torch=str(torch.__version__),
        python=platform.python_version(),
        numpy=np.__version__,
        setup_s=round(time.perf_counter() - start, 3),
    )
    print("SETUP", setup, "RSS", rss(), flush=True)
    save(out / "config.json", setup)
    fit_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        now = time.perf_counter()
        model.train()
        torch.manual_seed(s + epoch)
        train = parts[0][torch.randperm(len(parts[0]), generator=rng).numpy()]
        total = 0.0
        for i in range(0, len(train), 512):
            b = train[i : i + 512]
            opt.zero_grad(set_to_none=True)
            for k in range(0, len(b), args.micro):
                chunk = b[k : k + args.micro]
                target = torch.from_numpy(y[chunk]).to(args.device)
                o = model(*batch(chunk), target=target)
                loss, terms = objective(o, target, step)
                if not torch.isfinite(loss):
                    raise FloatingPointError(step)
                (loss * (len(chunk) / len(b))).backward()
                total += loss.item() * len(chunk)
                del o, loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), 15.0, error_if_nonfinite=True)
            opt.step()
            step += 1
        trained = time.perf_counter()
        dev, _ = evaluate(parts[1])
        ended = time.perf_counter()
        record = dict(
            epoch=epoch,
            updates=step,
            train_s=round(trained - now, 4),
            dev_s=round(ended - trained, 4),
            seconds=round(ended - now, 4),
            beta=terms["beta"],
            loss=total / len(train),
            dev=dev,
            rss_mib=rss(),
        )
        log.append(record)
        if dev["mcc"] > best:
            best = dev["mcc"]
            best_e = epoch
            stale = 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            stale += 1
        save(out / "epochs.json", log)
        print(
            "EPOCH",
            epoch,
            step,
            "s",
            record["seconds"],
            "rss",
            rss(),
            "dev",
            round(dev["acc"], 4),
            round(dev["mcc"], 4),
            flush=True,
        )
        if stale >= args.patience:
            break
    fit_end = time.perf_counter()
    model.load_state_dict(torch.load(out / "best.pt", map_location=args.device, weights_only=True))
    dev, d = evaluate(parts[1])
    assert dev == log[best_e - 1]["dev"]
    test, t = evaluate(parts[2])
    pred = out / "predictions.csv"
    with pred.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "ticker", "T", "D", "split", "y", "p_up", "prediction"])
        for ids, p in [(parts[1], d), (parts[2], t)]:
            for i, v in zip(ids, p):
                row = rows[i]
                w.writerow(
                    [
                        ds,
                        row["ticker"],
                        row["T"],
                        row["D"],
                        row["split"],
                        int(y[i]),
                        float(v),
                        int(v > 0.5),
                    ]
                )
    summary = dict(
        **setup,
        best_epoch=best_e,
        epochs=len(log),
        updates=step,
        dev=dev,
        test=test,
        first_epoch_s=log[0]["seconds"],
        median_epoch_s=round(statistics.median(q["seconds"] for q in log[1:] or log), 4),
        train_dev_s=round(fit_end - fit_start, 3),
        elapsed_s=round(time.perf_counter() - start, 3),
        peak_rss_mib=rss(),
        gpu_peak_mib=(
            round(torch.cuda.max_memory_allocated() / 1024**2, 2) if args.device == "cuda" else None
        ),
        weights_sha256=sha(out / "best.pt"),
        predictions_sha256=sha(pred)
    )
    save(out / "summary.json", summary)
    print("RESULT", json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["CMIN-US", "CMIN-CN", "AgentPEN-US"])
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--micro", type=int, default=512)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    assert min(a.threads, a.epochs, a.patience, a.micro) > 0 and a.micro <= 512
    main(a)
