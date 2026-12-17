# Codex 辅助编写本模块，生成计划、验证输入与续跑凭据。人工复核见 README_C。
import argparse
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
from data.contracts import require, validate_complexity
from data.c_dataset import MarketData, validate_samples
from eval.metrics import binary_metrics
from eval.train import run, DEFAULTS
from scripts.atomic_io import atomic_json
from scripts.build_gte_manifest import ROOT, read, sha, verify
from scripts.make_random_complexity import random_complexity

MAIN = ["B2", "CAF", "B6", "B7", "A6", "A7"]
TEXT = ["B1", "Zero"]
HISTORY = {"US": {"train": 74603, "val": 10014, "test": 14892}, "CN": {"train": 188685, "val": 28447}}
VIEWS = ["samples.parquet", "samples_b3.parquet", "samples_b5.parquet"]
SIGNALS = ["complexity.parquet", "complexity_rho0.parquet"]
FROZEN = {
    k: v
    for k, v in DEFAULTS.items()
    if k not in ("artifact_root", "output_root", "model", "seed", "market", "device", "complexity_file")
}
FROZEN.update(optimizer="Adam", cache_batches=True, auxiliary_daily_direction_weight=0.5)


def plan(scope, seeds, models=None, c7=False):
    jobs = []
    for market in (["US"] if c7 else ["US", "CN"]):
        allowed = MAIN[:2] if c7 else MAIN + (TEXT if market == "US" else [])
        for model in models or (MAIN if scope == "subset" and not c7 else allowed):
            if model not in allowed:
                continue
            test = not c7 and scope == "full" and market == "US" and model in MAIN
            for seed in seeds:
                jobs.append(
                    dict(
                        market=market,
                        model=model,
                        seed=seed,
                        splits=["val", "test"] if test else ["val"],
                    )
                )
    return jobs


def windows(d, name, test):
    filters = None if test else [("split", "in", ["train", "val"])]
    return (
        pd.read_parquet(d / name, filters=filters).set_index("sid", verify_integrity=True).sort_index()
    )


def compare_views(a, b):
    pd.testing.assert_frame_equal(a[["ticker", "T", "split", "y"]], b[["ticker", "T", "split", "y"]])
    np.testing.assert_array_equal(np.stack(a.price_feat), np.stack(b.price_feat))


def check_signal(frame, h, rho):
    validate_complexity(frame, h, rho)
    ordered = frame.set_index("hid").loc[h.hid]
    random = random_complexity(h, 2026)
    require(
        not np.array_equal(ordered.s_hat_P.to_numpy(), random.s_hat_P.to_numpy()), "synthetic signal"
    )


def preflight(art, m, scope, gte, c7):
    d = art / m
    verify(art, m, gte)
    h = pd.read_parquet(d / "headlines.parquet")
    a = read(art / "manifest.json")
    require(a["scope"] == scope and a["version"], "A scope/version")
    spec = a["markets"][m]
    require(
        spec["headline_hid_text_sha256"] == gte[m]["identity"]["headline_hid_text_sha256"],
        "A fingerprint",
    )
    test = scope == "full" and m == "US" and not c7
    base = None
    for name in VIEWS:
        require(sha(d / name) == spec["sha256"][name], name)
        view = windows(d, name, test)
        validate_samples(view.reset_index(), h)
        if base is None:
            base = view
        else:
            compare_views(base, view)
    counts = base.split.value_counts().to_dict()
    expected = {k: spec["counts"][k] for k in (["train", "val", "test"] if test else ["train", "val"])}
    require(counts == expected and min(counts.values()) > 0, "A split counts")
    print(m, counts, "historical", HISTORY[m], flush=True)
    inputs = dict(
        version=a["version"], manifest=sha(art / "manifest.json"), gte=gte[m]["files"], counts=counts
    )
    if not c7:
        inputs["signals"] = {}
        for name in SIGNALS:
            path = d / name
            require(not (path.resolve().parent / "SYNTHETIC_ONLY.json").exists(), "random table")
            check_signal(pd.read_parquet(path), h, "rho0" in name)
            inputs["signals"][name] = sha(path)
    return inputs, base


def code_hash():
    parts = [p for sub in ("scripts", "data", "models", "eval") for p in (ROOT / sub).rglob("*.py")]
    return hashlib.sha256(
        json.dumps({p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(parts)}).encode()
    ).hexdigest()


def aligned(frame, base, split):
    x = frame.set_index("sid", verify_integrity=True).sort_index()
    ref = base.loc[base.split == split]
    require(len(ref) > 0 and x.index.equals(ref.index), "sid mismatch")
    for col in ("ticker", "T", "y"):
        require(np.array_equal(x[col], ref[col]), col + " mismatch")
    return x.reset_index()


def validate_run(folder, job, base):
    scores = read(folder / "metrics.json")["splits"]
    require(sorted(scores) == sorted(job["splits"]), "split mismatch")
    files = ["config.json", "meta.json", "epochs.jsonl", "best.pt", "metrics.json"]
    if "test" not in scores:
        require(not any(folder.glob("test_*")), "unexpected test output")
    for split in scores:
        files.extend([split + "_predictions.csv", split + "_attention.jsonl"])
        df = aligned(
            pd.read_csv(
                folder / files[-2], dtype={"ticker": str, "T": str}, float_precision="round_trip"
            ),
            base,
            split,
        )
        probs = df[["p_down", "p_up"]].to_numpy()
        require(np.array_equal(probs.argmax(1), df.prediction), "prediction mismatch")
        for k, v in binary_metrics(df.y, probs).items():
            require(np.isclose(scores[split][k], v, rtol=0, atol=1e-10), "metric " + k)
    for f in files:
        require(
            (folder / f).is_file() and (f.endswith("attention.jsonl") or (folder / f).stat().st_size), f
        )
    return {f: sha(folder / f) for f in files}


def lookup(root, job, key, base):
    for path in sorted(
        (root / job["market"]).glob("*_" + job["model"] + "_s" + str(job["seed"]) + "/receipt.json"),
        reverse=True,
    ):
        try:
            rec = read(path)
            if rec["key"] == key and rec["files"] == validate_run(path.parent, job, base):
                return path.parent
        except (ValueError, KeyError, TypeError, OSError, IndexError) as e:
            print("Rejected", path, e)
    return None


def run_one(art, root, job, key, base, random=None):
    m, model, seed = (job[k] for k in ("market", "model", "seed"))
    old = lookup(root, job, key, base)
    if old:
        print("Verified", old)
        return old
    name = {"A6": "CAF", "A7": "CAF", "Zero": "B2"}.get(model, model)
    signal = str(random.resolve()) if random else SIGNALS[int(model == "A7")]
    cfg = dict(
        key["config"],
        market=m,
        model=name,
        experiment=model,
        seed=seed,
        artifact_root=str(art.resolve()),
        output_root=str((root / m).resolve()),
        device=key["device"],
        zero_text=model == "Zero",
        shuffle_complexity=model == "A6",
        complexity_file=signal,
        random_signal_seed=2026 if random else None,
    )
    val = "test" not in job["splits"]
    store = MarketData(
        art / m,
        use_news=name != "B1",
        use_complexity=name in ("B6", "B7", "CAF"),
        complexity_file=signal,
        shuffle_complexity=model == "A6",
        seed=seed,
        exclude_test=val,
    )
    start = time.monotonic()
    try:
        folder = run(cfg, validation_only=val, prepared=store)
    finally:
        store.close()
    atomic_json(
        folder / "receipt.json",
        dict(key=key, files=validate_run(folder, job, base), seconds=time.monotonic() - start),
    )
    return folder


def synthetic(art, root):
    dest = root / "random" / "US"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "complexity.parquet"
    frame = random_complexity(pd.read_parquet(art / "US/headlines.parquet"), seed=2026)
    if not path.exists():
        atomic_json(dest / "SYNTHETIC_ONLY.json", dict(seed=2026, kind="random_complexity"))
        frame.to_parquet(path, index=False)
    require(read(dest / "SYNTHETIC_ONLY.json")["seed"] == 2026, "marker")
    pd.testing.assert_frame_equal(frame, pd.read_parquet(path), check_exact=True)
    return path


def execute(paired=None):
    c7 = paired is not None
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=["subset", "full"], required=True)
    p.add_argument("--config", type=Path, default=Path("configs/c_main.json"))
    for k in ["artifact-root", "output-root", "manifest" if c7 else "c7-root"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seeds", nargs="+", type=int, choices=[0, 1, 2])
    if not c7:
        p.add_argument("--models", nargs="+", choices=MAIN + TEXT)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    seeds = a.seeds or ([0] if a.scope == "subset" else [0, 1, 2])
    jobs = plan(a.scope, seeds, getattr(a, "models", None), c7)
    art, root = a.artifact_root, a.output_root
    prior = root if c7 else a.c7_root
    manifest = a.manifest if c7 else prior / "gte_manifest.json"
    cfg = read(a.config)
    diff = {
        k: [cfg.get(k), FROZEN.get(k)] for k in cfg.keys() | FROZEN.keys() if cfg.get(k) != FROZEN.get(k)
    }
    previous = prior / "frozen.json"
    inputs = ["manifest.json", "headlines.parquet", *VIEWS, "emb/"] + ([] if c7 else SIGNALS)
    require(len(set(seeds)) == len(seeds), "duplicate seeds")
    if not c7 and a.models:
        require(len(a.models) == len(set(a.models)), "duplicate models")
    if a.dry_run:
        print(
            json.dumps(
                dict(
                    scope=a.scope,
                    config=cfg,
                    differences=diff,
                    artifact_root=str(art),
                    inputs=inputs,
                    manifest=str(manifest),
                    c7_match=read(previous) == cfg if previous.exists() else None,
                    jobs=jobs,
                ),
                indent=2,
            )
        )
        return
    require(cfg == FROZEN, "configuration mismatch " + str(diff))
    require(
        not art.resolve().is_relative_to(root.resolve())
        and not root.resolve().is_relative_to(art.resolve()),
        "separate output root required",
    )
    root.mkdir(parents=True, exist_ok=True)
    gte = read(manifest)
    code = code_hash()

    def key(job, inputs, control):
        return dict(
            job=job, scope=a.scope, config=cfg, device=a.device, inputs=inputs, code=code, c7=control
        )

    if not c7:
        require(root.resolve() != prior.resolve(), "separate C7 root")
    if c7:
        for file, value in [(previous, cfg), (root / "gte_manifest.json", gte)]:
            if file.exists():
                require(read(file) == value, "new C7 root needed")
            else:
                atomic_json(file, value)
    else:
        require(read(previous) == cfg, "C7 training settings")
        data, base = preflight(art, "US", a.scope, gte, True)
        data["random_sha"] = sha(synthetic(art, prior))
        for j in plan(a.scope, seeds, c7=True):
            require(lookup(prior, j, key(j, data, True), base) is not None, "C7 incomplete " + str(j))
    state = dict(
        scope=a.scope, config=cfg, code=code, device=a.device, c7=c7, jobs=jobs, runs={}, gte=gte
    )
    record = root / ("plan_" + str(time.time_ns()) + ".json")

    def publish():
        atomic_json(record, state)
        atomic_json(root / "active.json", state)

    publish()
    for m in dict.fromkeys(j["market"] for j in jobs):
        data, base = preflight(art, m, a.scope, gte, c7)
        rand = synthetic(art, root) if c7 else None
        if c7:
            data["random_sha"] = sha(rand)
            for seed in seeds:
                paired(seed)
        for i, j in enumerate(jobs):
            if j["market"] == m:
                folder = run_one(art, root, j, key(j, data, c7), base, rand)
                state["runs"][str(i)] = folder.relative_to(root.resolve()).as_posix()
                publish()
