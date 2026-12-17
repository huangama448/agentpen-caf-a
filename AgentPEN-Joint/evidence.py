"""Independent replay, paired loss tests, and matched interventions on the fitted joint network."""

from pathlib import Path
from collections import defaultdict
import json, argparse, math
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from train import HERE, sha, ranking, restore, write, Config, AgentPEN
from experiment import DS, ARMS, getdata, arm_data
from retrospective_fit import retrospective


def crossentropy(y, p):
    return -np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1))


def stats(y, p):
    pred = (p > 0.5).astype(int)
    return dict(
        n=len(y),
        up=int(y.sum()),
        called_up=int(pred.sum()),
        acc=float((pred == y).mean()),
        mcc=float(matthews_corrcoef(y, pred)),
        auc=float(roc_auc_score(y, p)),
        ce=float(crossentropy(y, p).mean()),
    )


def blockci(day, diff, L=5, n=5000):
    # Keep the date cross-section together and draw moving blocks of trading dates, circular endpoints.
    rng = np.random.default_rng(193)
    _, ids = np.unique(day, return_inverse=True)
    size = np.bincount(ids)
    total = np.bincount(ids, weights=diff)
    nd = len(size)
    starts = rng.integers(0, nd, size=(n, math.ceil(nd / L)))
    take = ((starts[:, :, None] + np.arange(L)) % nd).reshape(n, -1)[:, :nd]
    draws = total[take].sum(1) / size[take].sum(1)
    return [float(diff.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()]


@torch.inference_mode()
def score(net, d, ii, jj=None, batchsize=137, no_price=False, repr_only=False):
    pred = []
    if jj is None:
        jj = ii
    assert len(ii) == len(jj)
    if repr_only:
        hook = net.tap.final.register_forward_pre_hook(
            lambda _, args: pred.append(args[0][:, 2:].cpu().numpy().copy())
        )
    for j in range(0, len(ii), batchsize):
        b = ii[j : j + batchsize]
        price = torch.from_numpy(d["price"][b])
        if no_price:
            price.zero_()
        ix = d["lookup"][jj[j : j + batchsize]]
        text = torch.from_numpy(d["vectors"][ix]).float()
        output = net(
            price,
            text,
            torch.from_numpy(ix != 0),
            valid=torch.from_numpy(d["valid"][b]),
            sample=False,
        )
        if not repr_only:
            pred.append(output["logits"].softmax(1)[:, 1].numpy())
    if repr_only:
        hook.remove()
    return np.concatenate(pred).astype("d")


def replay(ds, data, rows, meta, out, arm, retro, residual=False):
    loc = out / ds / arm
    net, f = restore(loc)
    curve = json.loads((loc / "epochs.json").read_text())
    result = json.loads((loc / "result.json").read_text())
    assert (
        f["seed"] == 0
        and f["epochs"] == len(curve) == 12
        and f["best"] == max(curve, key=ranking)
    )
    assert (
        f["dataset"] == ds
        and f["arm"] == arm == result["arm"]
        and result["dev"] == f["best"]["dev"]
    )
    assert f["config"]["residual"] == residual and f["config"]["final_prior"]
    assert f["train_sha"] == sha(HERE / "train.py") and f["experiment_sha"] == sha(
        HERE / "experiment.py"
    )
    assert f["data_sha"] == meta["data_sha256"] and f["keys_sha"] == meta["keys_sha256"]
    if meta.get("persistent_memory", False):
        assert f["driver_sha"] == sha(HERE / "memory_fit.py")
    if residual:
        assert f["driver_sha"] == sha(HERE / "sensitivity.py")
    if retro:
        assert f["uses_published_test_statistics"] and f["driver_sha"] == sha(
            HERE / "retrospective_fit.py"
        )
    assert sha(loc / "predictions.csv") == result["pred_sha"]
    df = pd.read_csv(loc / "predictions.csv", keep_default_na=False)
    d = arm_data(arm, data, rows)
    ix = np.flatnonzero(d["split"] != 0)
    gpu = score(net, d, ix)
    truth = pd.DataFrame(rows).iloc[ix].reset_index(drop=True)
    ref = df.merge(
        truth[["ticker", "D"]].assign(index0=ix), on=["ticker", "D"], validate="1:1"
    ).sort_values("index0")
    assert np.array_equal(ref.index0, ix)
    for field in ["dataset", "ticker", "T", "D", "split", "y"]:
        assert np.array_equal(ref[field].astype(str), truth[field].astype(str))
    assert np.array_equal(ref.prediction, ref.p_up > 0.5)
    error = float(abs(gpu - ref.p_up.values).max())
    changed = int(((gpu > 0.5) != ref.prediction).sum())
    assert error < 1e-5 and not changed, (ds, arm, error, changed)
    evidence = dict(
        dataset=ds,
        arm=arm,
        system=f["system"],
        selected=f["best"]["epoch"],
        fit_s=f["fit_s"],
        n=len(ix),
        max_error=error,
        changed=changed,
    )
    tests = []
    for s in ["dev", "test"]:
        g = ref[ref.split == s]
        cal = stats(g.y.values, g.p_up.values)
        for k, v in cal.items():
            assert abs(result[s][k] - v) < 1e-6, (k, v, result[s][k])
        tests.append(
            dict(dataset=ds, arm=arm, split=s, epoch=evidence["selected"], **cal)
        )
    print(
        ds,
        arm,
        error,
        changed,
        "test",
        round(tests[-1]["acc"], 5),
        round(tests[-1]["mcc"], 5),
        round(tests[-1]["auc"], 5),
        flush=True,
    )
    return evidence, tests, ref[ref.split == "test"].p_up.values, net


def dayperm(net, data, df, ii, iterations=4999):
    # All pairwise outcomes once, and then independent uniform within-block reassignments.
    # Include the identity in the permutation scheme, unlike the training stress test.
    match = defaultdict(list)
    nnews = (data["lookup"] != 0).sum(1)
    for i in ii:
        if nnews[i] > 0:
            match[(df["T"].iat[i], df.D.iat[i], nnews[i])].append(i)
    groups = [np.array(g) for g in match.values() if len(g) > 1]
    a = np.concatenate([np.repeat(g, len(g)) for g in groups])
    b = np.concatenate([np.tile(g, len(g)) for g in groups])
    pred = score(net, data, a, b, batchsize=256)
    choice = np.concatenate(groups)
    assert np.array_equal(a[a == b], choice)
    loss = crossentropy(data["y"][a], pred)
    original = loss[a == b].mean()
    rng = np.random.default_rng(170)
    start = 0
    null = np.zeros(iterations)
    prob_delta = []
    class_delta = []
    meanloss = []
    matched_loss = []
    for g in groups:
        n = len(g)
        finish = start + n * n
        m = loss[start:finish].reshape(n, n)
        p = pred[start:finish].reshape(n, n)
        perm = rng.random((iterations, n)).argsort(1)
        null += m[np.arange(n), perm].sum(1)
        other = ~np.eye(n, dtype=bool)
        meanloss.extend(m.diagonal())
        matched_loss.extend((m * other).sum(1) / (n - 1))
        prob_delta.extend((abs(p - p.diagonal()[:, None]) * other).sum(1) / (n - 1))
        class_delta.extend(
            ((p > 0.5) != (p.diagonal()[:, None] > 0.5)).sum(1) / (n - 1)
        )
        start = finish
    assert start == len(a)
    null /= len(choice)
    pval = float((1 + np.sum(null <= original + 1e-12)) / (1 + iterations))
    gain = np.asarray(matched_loss) - meanloss
    interval = blockci(df.D.values[choice], gain)
    return dict(
        eligible=len(choice),
        strata=len(groups),
        mean_abs_p_change=float(np.mean(prob_delta)),
        mean_flip=float(np.mean(class_delta)),
        ce_correct=float(original),
        ce_force_other=float(np.mean(matched_loss)),
        matched_gain=interval[0],
        lo=interval[1],
        hi=interval[2],
        perm_p=pval,
        bonferroni_p=min(1.0, 3 * pval),
        draws=iterations,
        pair_scores=len(a),
    )


def pastplacebo(net, data, df, ii, p):
    # Most recent previous same-stock window with equal number of nonpadding slots and no shared vector.
    days = df["T"].values.astype("datetime64[D]").astype(int)
    stock = df.ticker.values
    ix = data["lookup"]
    count = (ix != 0).sum(1)
    earlier = []
    available = []
    for j, i in enumerate(ii):
        if not count[i]:
            continue
        ids = np.flatnonzero(
            (stock == stock[i]) & (count == count[i]) & (days <= days[i] - 10)
        )
        for q in ids[np.argsort(-days[ids])]:
            if not np.intersect1d(ix[i][ix[i] != 0], ix[q]).size:
                available.append(j)
                earlier.append(q)
                break
    sel = np.array(available)
    t = ii[sel]
    counter = score(net, data, t, np.array(earlier))
    diff = crossentropy(data["y"][t], counter) - crossentropy(data["y"][t], p[sel])
    ci = blockci(df.D.values[t], diff)
    return dict(
        eligible=len(t),
        mean_age=float((days[t] - days[earlier]).mean()),
        mean_abs_p_change=float(np.mean(abs(p[sel] - counter))),
        gain=ci[0],
        lo=ci[1],
        hi=ci[2],
    )


def assess(ds, out, retro, residual=False, loader=None):
    data, rows, meta = (loader or (retrospective if retro else getdata))(ds)
    df = pd.DataFrame(rows)
    ii = np.flatnonzero(data["split"] == 2)
    y = data["y"][ii]
    records = []
    replays = []
    p = {}
    for arm in ARMS:
        ev, tests, p[arm], net = replay(ds, data, rows, meta, out, arm, retro, residual)
        if arm == "joint":
            model = net
        records += tests
        replays.append(ev)
    ticks = df.D.values[ii]
    base = crossentropy(y, p["joint"])
    pair = df.iloc[ii][["ticker", "T", "D", "y", "selected"]].copy()
    comparisons = []
    for arm in ARMS:
        pair[arm] = p[arm]
        if arm == "joint":
            continue
        diff = crossentropy(y, p[arm]) - base
        ci = blockci(ticks, diff)
        acc = ((p["joint"] > 0.5) == y).astype(int) - ((p[arm] > 0.5) == y).astype(int)
        acc_ci = blockci(ticks, acc)
        comparisons.append(
            dict(
                dataset=ds,
                against=arm,
                n=len(ii),
                dates=len(np.unique(ticks)),
                loss_gain=ci[0],
                lo=ci[1],
                hi=ci[2],
                acc_gain=acc_ci[0],
                acc_lo=acc_ci[1],
                acc_hi=acc_ci[2],
                corrected=int((acc > 0).sum()),
                broken=int((acc < 0).sum()),
            )
        )
    pair.to_csv(out / f"{ds}_paired.csv", index=False)
    check = dayperm(model, data, df, ii)
    past = pastplacebo(model, data, df, ii, p["joint"])
    ok = (
        all(x["lo"] > 0 for x in comparisons if x["against"] in ("price", "swapped"))
        and check["bonferroni_p"] < 0.05
    )
    print(
        "PAIRED",
        ds,
        check["eligible"],
        check["mean_abs_p_change"],
        check["perm_p"],
        ok,
        flush=True,
    )
    return (
        records,
        replays,
        comparisons,
        dict(dataset=ds, **check, incremental_evidence=ok),
        dict(dataset=ds, **past),
    )


def main(out, retro):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    blocks = [assess(ds, out, retro) for ds in DS]
    for k, name in enumerate(
        ["metrics", "replay", "paired_gains", "same_day", "older_text"]
    ):
        allrows = [r for s in blocks for r in (s[k] if k <= 2 else [s[k]])]
        pd.DataFrame(allrows).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--retro", action="store_true")
    a = p.parse_args()
    main(a.out, a.retro)
