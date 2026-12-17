# AI-assisted: Codex, based on provided C review script
from pathlib import Path
from zipfile import ZipFile
import sys, json, hashlib, io, shutil, urllib.request, math
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "bc_inputs"
D.mkdir(exist_ok=True)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(tag, name, digest):
    p = D / name
    if not p.exists():
        url = "https://github.com/huangama448/agentpen-caf-a/releases/download/" + tag + "/" + name
        print("下载", name, flush=True)
        tmp = D / (name + ".part")
        with urllib.request.urlopen(url, timeout=120) as f, tmp.open("wb") as t:
            shutil.copyfileobj(f, t)
        if sha(tmp) != digest:
            raise ValueError("下载校验失败 " + name)
        tmp.replace(p)
    if sha(p) != digest:
        raise ValueError("文件与指定版本不符 " + str(p))
    return p


def output(name):
    p = ROOT / "bc_results" / name
    p.mkdir(parents=True, exist_ok=False)
    print("写入", p, flush=True)
    (p / "run.json").write_text(
        json.dumps(
            dict(
                command=sys.argv,
                python=sys.version,
                pandas=pd.__version__,
                numpy=np.__version__,
                script_sha256=sha(__file__),
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    return p


def save(z, path):
    z.to_csv(path, index=False, encoding="utf-8-sig", compression="infer")


sys.path.insert(0, str(ROOT))
from eval.metrics import predictions_metrics

MODELS = ["CAF", "A7", "B2", "B6", "B7", "A6"]


def archive():
    return get(
        "c-stage3-main-v1",
        "C_stage3_results.zip",
        "39f3f2cf4b9030df2b46e27085fbb1718ed9b8d57dbbc164f5d949c26f757485",
    )


def formal():
    p = get(
        "a-formal-samples-v1",
        "A_stage2_handoff.zip",
        "027fd7a6490c19cfcb403bb003444fd3e94dece1f948cadf022a1cd7eb865a37",
    )
    with ZipFile(p) as z, ZipFile(io.BytesIO(z.read("A_formal_US.zip"))) as u:
        return pd.read_parquet(
            io.BytesIO(u.read("artifacts/US/samples.parquet")),
            columns=["sid", "ticker", "T", "y", "split", "hids", "mask"],
        ).query("split=='test'")


def load():
    out = {}
    key = None
    with ZipFile(archive()) as z:
        for name in MODELS:
            ps = []
            for s in range(3):
                path = f"US/{name}_{s}/test_predictions.csv"
                d = pd.read_csv(io.BytesIO(z.read(path)), dtype={"ticker": str, "T": str})
                d = d.set_index("sid", verify_integrity=True).sort_index()
                if key is None:
                    key = d[["ticker", "T", "y"]]
                pd.testing.assert_frame_equal(key, d[["ticker", "T", "y"]])
                assert len(d) == 14892 and d.prediction.isin([0, 1]).all()
                p = d[["p_down", "p_up"]].to_numpy()
                assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-5)
                assert np.array_equal(p.argmax(1), d.prediction)
                ps.append(d.prediction.to_numpy())
            out[name] = np.stack(ps)
    return key, out


def counts(y, a, b):
    a = a == y
    b = b == y
    n = [int(z.sum()) for z in [a & b, a & ~b, ~a & b, ~a & ~b]]
    assert sum(n) == len(y)
    assert np.isclose((n[1] - n[2]) / len(y), a.mean() - b.mean())
    return dict(n=len(y), both_ok=n[0], caf_only=n[1], ref_only=n[2], both_wrong=n[3], net=n[1] - n[2])


def block(key, ps, reps=5000):
    days, idx = np.unique(pd.to_datetime(key["T"]).to_numpy(), return_inverse=True)
    n = len(days)
    L = 5
    assert n >= L
    rng = np.random.default_rng(2026)
    draw = rng.integers(n - L + 1, size=(reps, math.ceil(n / L)))
    ids = (draw[:, :, None] + np.arange(L)).reshape(reps, -1)[:, :n]
    weights = np.stack([np.bincount(i, minlength=n) for i in ids])
    y = key.y.to_numpy(dtype=int)
    scores = {}
    for name, group in ps.items():
        per = []
        for p in group:
            h = np.bincount(4 * idx + 2 * y + p.astype(int), minlength=4 * n).reshape(n, 4)
            tn, fp, fn, tp = (weights @ h).astype(float).T
            den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            per.append(
                np.stack(
                    [
                        (tn + tp) / (tn + fp + fn + tp),
                        np.divide(tp * tn - fp * fn, den, out=np.zeros_like(den), where=den > 0),
                    ]
                )
            )
        scores[name] = np.mean(per, axis=0)
    rows = []
    for ref in ps:
        if ref == "CAF":
            continue
        for j, metric in enumerate(("acc", "mcc")):
            diff = (scores["CAF"] - scores[ref])[j]
            estimate = np.mean(
                [
                    predictions_metrics(y, a)[metric] - predictions_metrics(y, b)[metric]
                    for a, b in zip(ps["CAF"], ps[ref])
                ]
            )
            lo, hi = np.quantile(diff, [0.025, 0.975])
            rows.append(
                dict(
                    ref=ref,
                    metric=metric,
                    delta=estimate,
                    lo=lo,
                    hi=hi,
                    days=n,
                    length=L,
                    reps=reps,
                    seed=2026,
                )
            )
    return pd.DataFrame(rows)


# Codex: verify every archived window test and the three-seed means.
def verify_archive(key, ps, means, o):
    from eval.metrics import compare_predictions

    with ZipFile(archive()) as z:
        old = pd.read_csv(z.open("US_test/summary.csv")).set_index("model")
        tests = pd.read_csv(z.open("US_test/significance.csv"))
    for col in means.columns[1:]:
        np.testing.assert_allclose(means[col], old.loc[means.model, col + "_mean"], atol=1e-12)
    rows = []
    for r in tests.itertuples():

        def frame(model):
            p = ps[model]
            return key.reset_index().assign(
                prediction=p[0] if r.method == "seed0" else (p.sum(0) >= 2).astype(int)
            )

        result = compare_predictions(frame(r.baseline), frame(r.candidate))
        for k, v in result.items():
            oldval = getattr(r, k)
            if k == "bootstrap_ci95":
                oldval = json.loads(oldval)
            if isinstance(v, str):
                assert v == oldval
            else:
                np.testing.assert_allclose(v, oldval, atol=1e-12)
        rows.append(dict(baseline=r.baseline, candidate=r.candidate, method=r.method, **result))
    save(pd.DataFrame(rows), o / "window_significance.csv")
    print("Matched archived means and tests:", len(rows))


def analyse(key, ps, o, archive_us=True):
    perf = []
    paired = []
    y = key.y.to_numpy()
    for name, p in ps.items():
        for i, values in enumerate([*p, (p.sum(0) >= 2).astype(int)]):
            s = i if i < 3 else "vote"
            perf.append(dict(model=name, seed=s, **predictions_metrics(y, values)))
            if name != "CAF":
                a = ps["CAF"][i] if i < 3 else (ps["CAF"].sum(0) >= 2).astype(int)
                paired.append(dict(ref=name, seed=s, **counts(y, a, values)))
    perf = pd.DataFrame(perf)
    save(perf, o / "by_seed_and_vote.csv")
    save(pd.DataFrame(paired), o / "paired_counts.csv")
    means = (
        perf[perf.seed != "vote"]
        .groupby("model")[["acc", "mcc", "f1", "predicted_up_ratio"]]
        .mean()
        .reset_index()
    )
    if archive_us:
        verify_archive(key, ps, means, o)
    save(means, o / "means.csv")
    save(block(key, ps), o / "block_ci.csv")
    save(
        pd.DataFrame(
            [
                dict(baseline="constant_" + str(i), **predictions_metrics(y, np.full_like(y, i)))
                for i in (0, 1)
            ]
        ),
        o / "constant.csv",
    )
    print(means.to_string(index=False))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ci = pd.read_csv(o / "block_ci.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, metric in zip(axes, ["acc", "mcc"]):
        z = ci[ci.metric == metric]
        iy = np.arange(len(z))
        ax.hlines(iy, z.lo, z.hi, color="#549aa3", lw=2)
        ax.scatter(z.delta, iy, color="#14364b", zorder=3)
        ax.axvline(0, color="gray", ls="--")
        ax.set_yticks(iy, z.ref)
        ax.set_title("CAF minus reference / " + metric.upper())
    fig.tight_layout()
    fig.savefig(o / "intervals.png", dpi=180)
    plt.close(fig)


def coverage(key, ps, path, o):
    if sha(path) != "f65361ef18af4c1d16f04ccf87fd5ea6b1836480f2a16fe718b4cc0693bbb0e1":
        raise ValueError("Wrong B release")
    a = formal().set_index("sid", verify_integrity=True).sort_index()
    assert a.index.equals(key.index)
    assert np.array_equal(a.y, key.y) and np.array_equal(a.ticker.astype(str), key.ticker)
    assert np.array_equal(pd.to_datetime(a["T"]), pd.to_datetime(key["T"]))
    h = np.stack(a.hids)
    mask = np.stack(a["mask"]).astype(bool)
    q = pd.read_csv(path, compression="infer", usecols=["market", "hid", "called", "source_version"])
    assert q.market.eq("US").all() and q.source_version.eq("b-complexity-v2").all()
    q = q.set_index("hid", verify_integrity=True)
    assert len(q) == 670123 and q.called.isin([0, 1]).all() and q.called.sum() == 25280
    hit = np.zeros_like(mask)
    hit[mask] = q.loc[h[mask], "called"].to_numpy(dtype=bool)
    exposed = hit.any(1)
    tab = key.copy()
    tab["called_slots"] = hit.sum(1)
    res = []
    y = key.y.to_numpy()
    for s, (p, b) in enumerate(zip(ps["CAF"], ps["A7"])):
        tab[f"CAF_{s}"] = p
        tab[f"A7_{s}"] = b
        for name, z in [("all", np.ones(len(y), bool)), ("exposed", exposed), ("unexposed", ~exposed)]:
            if z.any():
                res.append(dict(group=name, seed=s, **counts(y[z], p[z], b[z])))
            else:
                res.append(dict(group=name, seed=s, n=0, status="no samples"))
    save(tab.reset_index(), o / "window_exposure.csv.gz")
    save(pd.DataFrame(res), o / "exposure_counts.csv")
    summary = dict(
        valid_slots=int(mask.sum()),
        calls_sha256=sha(path),
        unique_titles=int(pd.unique(h[mask]).size),
        unique_success=int(pd.unique(h[hit]).size),
        slots=int(hit.sum()),
        windows=len(a),
        exposed=int(exposed.sum()),
    )
    (o / "coverage.json").write_text(json.dumps(summary, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, unit, tot, num in [
        (axes[0], "Unique titles", summary["unique_titles"], summary["unique_success"]),
        (axes[1], "Windows", len(a), int(exposed.sum())),
    ]:
        ax.bar(["All", "With parsed Q1"], [tot, num], color=["#233f50", "#168479"])
        ax.set_title(unit + " / " + format(num / tot, ".1%"))
    fig.tight_layout()
    fig.savefig(o / "coverage.png", dpi=180)
    plt.close(fig)


def frozen(o, market):
    import torch
    from torch.utils.data import DataLoader
    from eval.train import MarketData, model_for, DailyDirectionAuxiliary, inputs, NEEDS_COMPLEXITY

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    art = ROOT / "artifacts" / market

    def infer(which):
        records = []
        with torch.inference_mode():
            for batch in DataLoader(store.split(which), batch_size=512, shuffle=False, num_workers=0):
                p = model(**inputs(batch, device)).softmax(-1).cpu().numpy()
                records.append(
                    pd.DataFrame(
                        dict(
                            sid=batch["sid"],
                            ticker=batch["ticker"],
                            T=batch["T"],
                            y=batch["y"].numpy(),
                            p_down=p[:, 0],
                            p_up=p[:, 1],
                            prediction=p.argmax(1),
                        )
                    )
                )
        return pd.concat(records).set_index("sid", verify_integrity=True).sort_index()

    def match(x, ref):
        old = pd.read_csv(io.BytesIO(ref)).set_index("sid", verify_integrity=True).sort_index()
        assert old.index.equals(x.index) and np.array_equal(old.y, x.y)
        np.testing.assert_allclose(old.p_up, x.p_up, atol=1e-4, rtol=0)

    rows = []
    paired = []
    preds = {}
    refkey = None
    with ZipFile(archive()) as z:
        for name in (["CAF"] if market == "US" else ["CAF", "B2", "B6", "A7"]):
            pp = []
            for seed in range(3):
                f = f"{market}/{name}_{seed}/"
                c = json.loads(z.read(f + "config.json"))
                assert c["seed"] == seed and c["market"] == market
                store = MarketData(
                    art,
                    c["sample_file"],
                    use_news=True,
                    use_complexity=c["model"].upper() in NEEDS_COMPLEXITY,
                    complexity_file=c["complexity_file"],
                    seed=seed,
                )
                model = model_for(c)
                if c.get("auxiliary_daily_direction_weight"):
                    model = DailyDirectionAuxiliary(model)
                ck = torch.load(io.BytesIO(z.read(f + "best.pt")), map_location="cpu", weights_only=True)
                model.load_state_dict(ck["model"])
                model.to(device).eval()
                match(infer("val"), z.read(f + "val_predictions.csv"))
                x = infer("test")
                if refkey is None:
                    refkey = x[["ticker", "T", "y"]]
                pd.testing.assert_frame_equal(refkey, x[["ticker", "T", "y"]])
                pp.append(x.prediction.to_numpy())

                def record(d, label):
                    save(d.reset_index(), o / f"{label}_{seed}.csv")
                    rows.append(
                        dict(
                            model=label,
                            seed=seed,
                            device=str(device),
                            **predictions_metrics(d.y, d.prediction),
                        )
                    )

                if market == "US":
                    match(x, z.read(f + "test_predictions.csv"))
                    p0 = pd.read_parquet(
                        art / c["complexity_file"], columns=["hid", "p0_up", "p0_down", "p0_unc"]
                    )
                    store.direction = p0.set_index("hid").loc[store.headlines.hid].to_numpy(np.float32)
                    altered = infer("test")
                    assert x.index.equals(altered.index)
                    record(altered, "CAF_fixed_P0")
                    paired.append(
                        dict(
                            ref="CAF_fixed_P0",
                            seed=seed,
                            **counts(
                                x.y.to_numpy(), x.prediction.to_numpy(), altered.prediction.to_numpy()
                            ),
                        )
                    )
                record(x, name)
                store.close()
            preds[name] = np.stack(pp)
    if market == "CN":
        analyse(refkey, preds, o, False)
    if paired:
        save(pd.DataFrame(paired), o / "direction_pairs.csv")
    save(pd.DataFrame(rows), o / "frozen_metrics.csv")


def main():
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    mode = sys.argv[1]
    if mode == "check":
        key, ps = load()
        print(key.shape, list(ps))
        return
    o = output(sys.argv[2])
    if mode in ("compare", "coverage"):
        key, ps = load()
        if mode == "compare":
            analyse(key, ps, o)
        else:
            path = (
                Path(sys.argv[3])
                if len(sys.argv) > 3
                else get(
                    "b-budget-evidence-v1",
                    "US_calls.csv.gz",
                    "f65361ef18af4c1d16f04ccf87fd5ea6b1836480f2a16fe718b4cc0693bbb0e1",
                )
            )
            coverage(key, ps, path, o)
    elif mode in ("cn", "p0"):
        frozen(o, "CN" if mode == "cn" else "US")
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
