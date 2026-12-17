"""Checks on frozen representations. No probing model is used for model selection."""

from evidence import *


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


def centers(embedding, tr, te, symbol):
    # Nearest-centroid stock identity probe fitted only on training data.
    classes, sizes = np.unique(symbol[tr], return_counts=True)
    center = embedding[tr].mean(0)
    x = normalize(embedding - center)
    proto = normalize(np.stack([x[tr[symbol[tr] == v]].mean(0) for v in classes]))
    decision = classes[(x[te] @ proto.T).argmax(1)]
    return (
        float((symbol[te] == decision).mean()),
        float((symbol[te] == classes[np.argmax(sizes)]).mean()),
        len(classes),
    )


def run(ds, out, retro):
    data, rows, meta = (retrospective if retro else getdata)(ds)
    df = pd.DataFrame(rows)
    symbol = df.ticker.values
    tr = np.flatnonzero((data["split"] == 0) & (data["lookup"][:, 0] != 0))
    test = np.flatnonzero((data["split"] == 2) & (data["lookup"][:, 0] != 0))
    joint, info = restore(out / ds / "joint")
    torch.manual_seed(0)
    init = AgentPEN(Config(**info["config"])).eval()
    init.fusion.center.copy_(joint.fusion.center)
    init.fusion.scale.copy_(joint.fusion.scale)
    delta = float(
        (joint.fusion.text.weight.detach() - init.fusion.text.weight.detach()).norm()
        / init.fusion.text.weight.detach().norm()
    )
    # Hash actual vector contents. A repeated news ID or equal vector cannot enter the strict probe.
    raw = data["vectors"]
    _, labels = np.unique(raw.view("V2048").ravel(), return_inverse=True)
    lut = labels.ravel()[data["lookup"]]
    seen = np.unique(lut[tr])
    familiar = np.isin(symbol[test], symbol[tr])
    novel = ~(np.isin(lut[test], seen) & (data["lookup"][test] != 0)).any(1)
    ii = np.arange(len(df))
    z0 = score(init, data, ii, no_price=True, repr_only=True)
    z1 = score(joint, data, ii, no_price=True, repr_only=True)
    gte = np.zeros((len(ii), 1024), "f")
    for j in range(10):
        gte += raw[data["lookup"][:, j]].astype("f")
    gte /= np.maximum((data["lookup"] != 0).sum(1), 1)[:, None]
    records = []
    for name, sub in [("familiar_symbol", familiar), ("no_train_vectors", familiar & novel)]:
        te = test[sub]
        if len(te) < 2:
            continue
        a, majority, n = centers(z0, tr, te, symbol)
        b, _, _ = centers(z1, tr, te, symbol)
        g, _, _ = centers(gte, tr, te, symbol)
        records.append(
            dict(
                dataset=ds,
                subset=name,
                training_classes=n,
                n=len(te),
                test_classes=len(np.unique(symbol[te])),
                train_majority=majority,
                mean_gte=g,
                random_repr=a,
                fitted_repr=b,
                projection_weight_delta=delta,
            )
        )
    ix = np.flatnonzero(data["split"] == 2)
    pred = score(joint, data, ix)
    no_text = dict(data, lookup=np.zeros_like(data["lookup"]))
    blank = score(joint, no_text, ix)
    no_price = score(joint, data, ix, no_price=True)
    random_pred = score(init, data, ix)
    # The deployment logits are never refitted with test labels.
    y = data["y"][ix]
    result = dict(
        dataset=ds,
        n=len(ix),
        initial_auc=roc_auc_score(y, random_pred),
        fitted_auc=roc_auc_score(y, pred),
        no_price_auc=roc_auc_score(y, no_price),
        no_news_auc=roc_auc_score(y, blank),
        mean_p_change_no_price=abs(no_price - pred).mean(),
        mean_p_change_no_text=abs(blank - pred).mean(),
        flip_no_price=int(((no_price > 0.5) != (pred > 0.5)).sum()),
        flip_no_text=int(((blank > 0.5) != (pred > 0.5)).sum()),
        update_l2_ratio=delta,
    )
    return records, result


def main(out, retro):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    records = []
    stats = []
    for ds in DS:
        r, s = run(ds, out, retro)
        records += r
        stats.append(s)
    pd.DataFrame(records).to_csv(out / "representation.csv", index=False)
    pd.DataFrame(stats).to_csv(out / "masked.csv", index=False)
    print(pd.DataFrame(records).round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--retro", action="store_true")
    a = p.parse_args()
    main(a.out, a.retro)
