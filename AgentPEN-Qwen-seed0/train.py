"""CMIN diagnostic reproduction. Selection is locked to dev and testing is separate."""

import json, sys, csv, time, math, hashlib, platform, resource, argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from model import AgentPEN, Config, objective

HERE = Path(__file__).resolve().parent
MARKETS = ["CMIN-US", "CMIN-CN"]


def sha(f):
    with f.open("rb") as a:
        return hashlib.file_digest(a, "sha256").hexdigest()


def write(f, obj):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    tmp.replace(f)


def metrics(y, p):
    assert y.shape == p.shape and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    tn, fp, fn, tp = map(int, np.bincount(2 * y + (p > 0.5), minlength=4))
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    ranks = np.argsort(p)
    so = p[ranks]
    ind = np.searchsorted(so, p[y == 1], side="left") + np.searchsorted(
        so, p[y == 1], side="right"
    )
    n1 = tp + fn
    auc = float((ind.sum() / 2 - n1 * n1 / 2) / (n1 * (len(y) - n1)))
    return dict(
        n=len(y),
        up=n1,
        called_up=fp + tp,
        acc=(tp + tn) / len(y),
        mcc=(tp * tn - fp * fn) / den if den else 0.0,
        auc=auc,
        ce=float(-np.log(np.maximum(1e-12, np.where(y, p, 1 - p))).mean()),
        p_min=float(p.min()),
        p_max=float(p.max()),
        sd=float(p.std()),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
    )


def ranking(entry):
    v = entry["dev"]
    # Ignore near-single-class checkpoints when alternatives are available.
    eligible = min(v["called_up"], v["n"] - v["called_up"]) >= 0.01 * v["n"]
    return (eligible, v["mcc"] if eligible else -v["ce"], -v["ce"], -entry["epoch"])


def load(ds):
    f = HERE / "bundles" / f"{ds}.npz"
    key = HERE / "inputs" / f"{ds}_diagnostic_keys.csv"
    meta = json.loads(f.with_suffix(".json").read_text())
    assert (
        meta["dataset"] == ds
        and sha(f) == meta["data_sha256"]
        and sha(key) == meta["keys_sha256"]
    )
    with key.open(encoding="utf-8-sig") as a:
        rows = list(csv.DictReader(a))
    with np.load(f, allow_pickle=False) as z:
        d = dict(z)
    assert len(rows) == len(d["split"]) == len(d["y"]) == meta["matched"]
    assert all(
        r["dataset"] == ds
        and int(r["y"]) == y
        and r["split"] == ["train", "dev", "test"][s]
        and r["T"] < r["D"]
        for r, s, y in zip(rows, d["split"], d["y"])
    )
    assert (
        d["valid"][:, -2:].all()
        and d["lookup"].min() >= 0
        and d["lookup"].max() < len(d["vectors"])
    )
    return d, rows, meta


def batch(d, i):
    ix = d["lookup"][i]
    return dict(
        price=torch.from_numpy(d["price"][i]),
        news=torch.from_numpy(d["vectors"][ix]).float(),
        mask=torch.from_numpy(ix != 0),
        valid=torch.from_numpy(d["valid"][i]),
    )


@torch.no_grad()
def evaluate(net, d, ix):
    net.eval()
    p = np.concatenate(
        [
            net.predict(**batch(d, ix[t : t + 256]))[0][:, 1].numpy()
            for t in range(0, len(ix), 256)
        ]
    )
    return p, metrics(d["y"][ix], p)


def restore(folder):
    info = json.loads((folder / "fit.json").read_text())
    assert (
        sha(folder / "best.pt") == info["weight_sha"]
        and sha(HERE / "model.py") == info["model_sha"]
    )
    net = AgentPEN(Config(**info["config"]))
    net.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    return net.eval(), info


def fit(ds, d, meta, folder, seed, epochs, conf):
    folder.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    net = AgentPEN(conf)
    train = np.flatnonzero(d["split"] == 0)
    dev = np.flatnonzero(d["split"] == 1)
    net.fusion.fit(torch.from_numpy(d["price"][train]), torch.from_numpy(d["valid"][train]))
    opt = torch.optim.Adam(net.parameters(), lr=1.0e-4, foreach=False)
    gen = torch.Generator().manual_seed(seed)
    record = []
    step = 0
    best = None
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        timer = time.perf_counter()
        torch.manual_seed(seed + epoch)
        net.train()
        order = train[torch.randperm(len(train), generator=gen).numpy()]
        sums = np.zeros(3)
        for i in range(0, len(order), 512):
            b = order[i : i + 512]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(b), 256):
                ids = b[j : j + 256]
                target = torch.from_numpy(d["y"][ids])
                out = net(**batch(d, ids), target=target)
                loss, stat = objective(out, target, step)
                assert torch.isfinite(loss)
                (loss * (len(ids) / len(b))).backward()
                sums += np.array([loss.item(), stat["main_ce"].item(), stat["kl"].item()]) * len(
                    ids
                )
                del out, loss
            torch.nn.utils.clip_grad_norm_(net.parameters(), 15.0, error_if_nonfinite=True)
            opt.step()
            step += 1
        _, v = evaluate(net, d, dev)
        sums /= len(train)
        entry = dict(
            epoch=epoch,
            steps=step,
            loss=sums[0],
            train_ce=sums[1],
            kl=sums[2],
            beta=stat["beta"],
            dev=v,
            seconds=round(time.perf_counter() - timer, 3),
        )
        if best is None or ranking(entry) > ranking(best):
            best = entry
            torch.save(net.state_dict(), folder / "best.tmp")
            (folder / "best.tmp").replace(folder / "best.pt")
        record.append(entry)
        write(folder / "epochs.json", record)
        print(
            "DEV",
            ds,
            seed,
            epoch,
            entry["seconds"],
            v["called_up"],
            round(v["mcc"], 5),
            round(v["auc"], 5),
            flush=True,
        )
    write(
        folder / "fit.json",
        dict(
            dataset=ds,
            seed=seed,
            config=asdict(conf),
            epochs=epochs,
            batch=512,
            micro=256,
            lr=1e-4,
            best=best,
            eligible=bool(ranking(best)[0]),
            fit_s=round(time.perf_counter() - started, 3),
            weight_sha=sha(folder / "best.pt"),
            model_sha=sha(HERE / "model.py"),
            train_sha=sha(HERE / "train.py"),
            data_sha=meta["data_sha256"],
            keys_sha=meta["keys_sha256"],
            parameters=sum(i.numel() for i in net.parameters()),
            torch=str(torch.__version__),
            python=platform.python_version(),
            numpy=np.__version__,
            system=platform.system(),
            threads=torch.get_num_threads(),
            rss_mib=round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if sys.platform == "darwin" else 1024),
                2,
            ),
        ),
    )
    print("LOCKED", ds, seed, best["epoch"], round(best["dev"]["mcc"], 5), flush=True)


def test(folder, d, rows):
    net, info = restore(folder)
    assert not (folder / "result.json").exists()
    result = {}
    with (folder / "predictions.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        fields = ["dataset", "ticker", "T", "D", "split", "y"]
        w.writerow(fields + ["p_up", "prediction"])
        for n, name in [(1, "dev"), (2, "test")]:
            ix = np.flatnonzero(d["split"] == n)
            p, v = evaluate(net, d, ix)
            if n == 1:
                assert v == info["best"]["dev"]
            for j, x in zip(ix, p):
                w.writerow([rows[j][k] for k in fields] + [float(x), int(x > 0.5)])
            result[name] = v
    result["pred_sha"] = sha(folder / "predictions.csv")
    write(folder / "result.json", result)
    print("EVALUATED", info["dataset"], info["seed"], flush=True)


def run(path, seeds, epochs, phase, markets, conf):
    for ds in markets:
        d, rows, meta = load(ds)
        for i in seeds:
            f = path / ds / f"seed_{i}"
            if phase == "fit":
                fit(ds, d, meta, f, i, epochs, conf)
            else:
                info = json.loads((f / "fit.json").read_text())
                assert (
                    info["dataset"],
                    info["seed"],
                    info["data_sha"],
                    info["keys_sha"],
                    info["train_sha"],
                ) == (ds, i, meta["data_sha256"], meta["keys_sha256"], sha(HERE / "train.py"))
                test(f, d, rows)
        del d, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["fit", "test", "all"])
    ap.add_argument("path", type=Path)
    ap.add_argument("--markets", nargs="+", choices=MARKETS, default=MARKETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--target-posterior", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for phase in ["fit", "test"] if a.phase == "all" else [a.phase]:
        run(
            a.path,
            a.seeds,
            a.epochs,
            phase,
            a.markets,
            Config(residual=not a.no_residual, final_prior=not a.target_posterior),
        )
