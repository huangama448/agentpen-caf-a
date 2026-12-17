"""Subset robustness and the amount of overlap retained after swapping."""

from evidence import *
from experiment import rearrange


def overlap(d, rows):
    ix = d["lookup"]
    q = rearrange(rows, ix)
    tr = np.flatnonzero(d["split"] == 0)
    te = np.flatnonzero(d["split"] == 2)
    # Lookup codes are already unique by vector content in main data, apart from the padding row.
    hit = np.isin(ix[te], np.unique(ix[tr])) & (ix[te] > 0)
    unique = (ix[te, 0] > 0) & (~hit.any(1))
    adjusted = q[te]
    swapped = adjusted != te
    sim = []
    equal = []
    for i, j in zip(te[swapped], adjusted[swapped]):
        left = set(ix[i]) - {0}
        right = set(ix[j]) - {0}
        sim.append(len(left & right) / len(left | right))
        equal.append(left == right)
    return (
        te,
        unique,
        dict(
            test_n=len(te),
            empty=int((ix[te, 0] == 0).sum()),
            shared_train=int(hit.any(1).sum()),
            changed_pair=int(swapped.sum()),
            identical_after=int(sum(equal)),
            jaccard=float(np.mean(sim)),
        ),
    )


def main(out):
    stats0 = []
    for ds in DS:
        d, rows, m = getdata(ds)
        te, unique, meta = overlap(d, rows)
        p = pd.read_csv(out / f"{ds}_paired.csv", keep_default_na=False)
        assert np.array_equal(p.y, d["y"][te])
        assert np.array_equal(p.ticker, pd.DataFrame(rows).ticker.values[te])
        assert np.array_equal(p.D, pd.DataFrame(rows).D.values[te])
        p = p[unique]
        vals = {}
        for arm in ARMS:
            s = stats(p.y.values, p[arm].values)
            vals.update({f"{arm}_{k}": s[k] for k in ["acc", "auc", "ce"]})
        for arm in ["price", "swapped"]:
            diff = crossentropy(p.y.values, p[arm].values) - crossentropy(
                p.y.values, p.joint.values
            )
            vals.update(
                dict(
                    zip(
                        [arm + "_gain", arm + "_lo", arm + "_hi"],
                        blockci(p.D.values, diff),
                    )
                )
            )
        stats0.append(dict(dataset=ds, **meta, novel_n=len(p), **vals))
    df = pd.DataFrame(stats0)
    print(
        df[
            [
                "dataset",
                "novel_n",
                "joint_auc",
                "price_auc",
                "price_gain",
                "price_lo",
                "price_hi",
            ]
        ].to_string(index=False)
    )
    df.to_csv(out / "novel.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.out)
