"""Exploratory retrodiction only. Profiles tuned to published test statistics live under retrospective/."""

import numpy as np
import pandas as pd
import argparse, json, sys
from pathlib import Path
from windows import H, REF, DS, get, dates, prices, sha
from inverse import add_adjustments
from source_data.features import fingerprint

R = H / "retrospective"
R.mkdir(exist_ok=True)


def keyset(ds, profile):
    df = pd.read_parquet(H / "data" / f"{ds}_windows.parquet")
    m = profile.assignment
    if profile.condition.endswith(("_stock", "_market")):
        df = add_adjustments(df)
    split = np.searchsorted(REF[ds]["dates"], df[profile.day].values, side="right") - 1
    valid = (
        (split >= 0)
        & (split < 3)
        & (df[m + "_total"].values > 0)
        & (df[m + "_" + profile.condition].values >= int(profile.min_count))
    )
    if profile.up > 0:
        valid &= (df.ret.values >= profile.up) | (df.ret.values < -profile.down)
    ids = df.loc[valid].copy().reset_index(drop=True)
    sp = split[valid].astype("int8")
    assert not ids.duplicated(["ticker", "D"]).any()
    for j, name in enumerate(["train", "dev", "test"]):
        assert int(profile[name + "_up"]) == ids.loc[sp == j, "y"].sum()
        assert int(profile[name + "_down"]) == (ids.loc[sp == j, "y"] == 0).sum()
    return ids, sp


def make(ds, src, prev, tmp):
    path = H / "inverse/best.csv"
    profile = pd.read_csv(path).query('dataset==@ds and profile=="mapped_joint"').iloc[0]
    ids, sp = keyset(ds, profile)
    print(
        "posthoc",
        ds,
        profile.assignment,
        profile.condition,
        profile.min_count,
        profile.ends,
        np.bincount(sp),
        flush=True,
    )
    p, n, source = get(src, ds)
    t = ids.row.values
    dp = dates(p.date)
    dn = dates(n.date)
    mode = profile.assignment
    if mode == "next":
        edges = dp[t[:, None] + np.arange(-5, 1)]
    elif mode == "strict5":
        edges = dp[t, None] + np.arange(-5, 1)
    else:
        raise ValueError(mode)
    assert profile.cap == "first1"
    first = np.full((len(ids), 5), -1, "i")
    g = n.groupby("ticker").indices
    for sym, group in ids.groupby("ticker"):
        i = group.index
        slots = g[sym]
        slots = slots[np.argsort(dn[slots], kind="stable")]
        loc = np.searchsorted(dn[slots], edges[i])
        a, b = np.nonzero(np.diff(loc, axis=1))
        first[i[a], b] = slots[loc[a, b]]
    q = np.where(first < 0, -1, n.relevance.values[first])
    assert np.array_equal(q.max(1), ids[mode + "_first1"])
    ends = np.array(list(map(int, profile.ends.split("-"))))
    bucket = np.digitize(q, ends, right=True)
    maxbin = bucket.max(1)
    for j in range(5):
        ix = (sp == 2) & (maxbin == j)
        assert ix.sum() == int(profile["n" + str(j)])
        if ix.any():
            assert np.isclose(
                ids.ret.values[ix].__abs__().mean(), profile["abs" + str(j)], atol=1e-7
            )
    # Bucket representatives; middle bucket fixed at 5. Only scored ticker pairs.
    projected = np.where(first < 0, -1, np.array([0, 2, 5, 8, 10])[bucket])
    age = dp[t, None] - edges[:, 1:]
    mask = (projected >= 5) & (first >= 0) & (n.duration.values[first] >= age)
    picked = np.zeros((len(ids), 10), "i")
    selected = np.zeros_like(mask)
    text = n.text.values
    for i in range(len(ids)):
        seen = set()
        for j in sorted(np.flatnonzero(mask[i]), key=lambda j: (-projected[i, j], -j)):
            k = first[i, j]
            if text[k] in seen:
                continue
            picked[i, len(seen)] = k + 1
            selected[i, j] = True
            seen.add(text[k])
    i, j = np.nonzero(first >= 0)
    art = first[i, j]
    assert np.all(dn[art] < dp[t[i]]) and np.all(n.ticker.values[art] == ids.ticker.values[i])
    details = pd.DataFrame(
        dict(
            sample=i,
            bin=j,
            hid=n.hid.values[art],
            source=n.ticker.values[art],
            file_day=n.date.values[art],
            asof=edges[i, j + 1].astype("datetime64[D]").astype(str),
            qwen=q[i, j],
            mapped=projected[i, j],
            selected=selected[i, j],
        )
    )
    details.to_parquet(R / f"{ds}_scoring.parquet", index=False)
    ix = np.unique(picked[picked > 0]) - 1
    vec = np.zeros((len(ix) + 1, 1024), "float16")
    if ds == DS[0]:
        bank = {}

        def extend(base):
            h = pd.read_parquet(base / "cache" / f"{ds}_articles.parquet")
            mat = np.load(base / "cache" / f"{ds}_gte.npy", mmap_mode="r")
            assert (
                fingerprint(h)
                == json.loads((base / "audit/encoding.json").read_text())[
                    "headline_hid_text_sha256"
                ]
            )
            bank.update({k: mat[v].copy() for k, v in zip(h.text, h.index)})

        extend(prev)
        extend(tmp)
        missing = n.iloc[ix][["hid", "text"]]
        missing = missing[~missing.text.isin(bank)].drop_duplicates("text").reset_index(drop=True)
        if len(missing):
            import importlib.util

            spec = importlib.util.spec_from_file_location("encoder", H / "code/encode_ap.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            ext = tmp / "extra"
            for name in ["cache", "audit"]:
                (ext / name).mkdir(parents=True, exist_ok=True)
            missing.index += 1
            missing.to_parquet(ext / "cache" / f"{ds}_articles.parquet")
            mod.HERE = ext
            mod.main(src / "score/gte", "mps")
            extend(ext)
            (R / "extra_encoding.json").write_bytes((ext / "audit/encoding.json").read_bytes())
        for i, s in enumerate(n.text.values[ix]):
            vec[i + 1] = bank[s]
    else:
        ext = src / "artifacts" / ds[-2:] / "emb"
        pos = json.loads((ext / "hid_index.json").read_text())
        mapping = np.array([pos[k] for k in n.hid])
        assert (
            fingerprint(n.iloc[np.argsort(mapping)])
            == json.loads((ext / "gte_meta.json").read_text())["identity"][
                "headline_hid_text_sha256"
            ]
        )
        vec[1:] = np.load(ext / "gte.npy", mmap_mode="r")[mapping[ix]]
    assert np.isfinite(vec).all() and np.allclose(
        np.linalg.norm(vec[1:].astype("f"), axis=1), 1, atol=0.003
    )
    look = np.searchsorted(np.r_[0, ix + 1], picked).astype("i")
    x = prices(p, ds)[t[:, None] + np.arange(-4, 1)].astype("f")
    k = R / f"{ds}_keys.csv"
    keys = ids[["ticker", "T", "D", "y", "ret"]].copy()
    keys.insert(0, "dataset", ds)
    keys["split"] = np.array(["train", "dev", "test"])[sp]
    keys["selected"] = (look > 0).sum(1)
    keys["qwen_max"] = q.max(1)
    keys["bucket"] = maxbin
    keys.to_csv(k, index=False)
    data = R / f"{ds}.npz"
    np.savez(
        data,
        price=x,
        valid=np.ones(x.shape[:2], bool),
        lookup=look,
        vectors=vec,
        y=ids.y.values.astype("int64"),
        split=sp,
    )
    (R / f"{ds}.json").write_text(
        json.dumps(
            dict(
                dataset=ds,
                n=len(ids),
                keys_sha256=sha(k),
                data_sha256=sha(data),
                best_sha=sha(path),
                uses_published_test_statistics=True,
                realized_return_screen=bool(profile.up > 0),
                empty=int((look[:, 0] == 0).sum()),
                profile="mapped_joint",
            ),
            indent=2,
        )
    )
    print("ready", ds, len(ix), "empty", int((look[:, 0] == 0).sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ["src", "prev", "tmp"]:
        p.add_argument(a, type=Path)
    p.add_argument("datasets", nargs="*")
    a = p.parse_args()
    for ds in a.datasets or DS:
        make(ds, a.src, a.prev, a.tmp)
