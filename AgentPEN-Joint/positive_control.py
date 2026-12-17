"""Independent controlled task on selected headlines, never used to issue market forecasts."""

from evidence import score, stats, dayperm, blockci, crossentropy
from experiment import getdata, DS, rearrange
from train import HERE, sha, fit, Config, restore, write, ranking
from pathlib import Path
import numpy as np
import pandas as pd
import re, json, torch, argparse
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from model import AgentPEN

WORDS = [
    r"\b(?:earnings?|eps|revenues?|profits?|profitable|profitability|quarterly|sales|q[1-4]|fiscal)\b",
    r"财报|业绩|营收|盈利|利润|年报|季报|半年报|中报|营业收入|销售额",
]


def extract(src):
    for ds in DS:
        p = (
            src / "score/input/AgentPEN-US_Qwen3-4B.parquet"
            if ds == DS[0]
            else src / "artifacts" / ds[-2:] / "headlines.parquet"
        )
        texts = (
            pd.read_parquet(p, columns=["hid", "text"])
            .set_index("hid", verify_integrity=True)
            .text
        )
        rec = pd.read_parquet(HERE / "data" / f"{ds}_chosen.parquet")[
            ["sample", "slot", "hid"]
        ]
        rec["hit"] = (
            texts.loc[rec.hid]
            .str.contains(WORDS[int(ds.endswith("CN"))], flags=re.I)
            .values
        )
        rec.to_parquet(
            HERE / "audit" / f"{ds}_topics.parquet", index=False, compression="zstd"
        )
        print(
            ds,
            len(rec),
            rec.hit.mean(),
            rec.groupby("sample").hit.max().mean(),
            flush=True,
        )


def topic(ds):
    d, rows, meta = getdata(ds)
    path = HERE / "audit" / f"{ds}_topics.parquet"
    tags = pd.read_parquet(path)
    assert tags[["sample", "slot", "hid"]].equals(
        pd.read_parquet(HERE / "data" / f"{ds}_chosen.parquet")[
            ["sample", "slot", "hid"]
        ]
    )
    assert np.array_equal(tags[["sample", "slot"]].values, np.argwhere(d["lookup"] > 0))
    y = np.zeros(len(rows), dtype="int64")
    y[tags.loc[tags.hit, "sample"]] = 1
    return dict(d, price=np.zeros_like(d["price"]), y=y), rows, meta, sha(path)


def train_controls(out, check):
    for ds in DS:
        d, rows, m, tag = topic(ds)
        if not check:
            f = out / ds
            fit(ds, d, m, f, 0, 12, Config(residual=False))
            h = json.loads((f / "fit.json").read_text())
            h.update(task="keyword_presence", topic_labels_sha=tag)
            write(f / "fit.json", h)
    tests = []
    for ds in DS:
        f = out / ds
        d, rows, m, tag = topic(ds)
        df = pd.DataFrame(rows)
        net, h = restore(f)
        assert (
            h["topic_labels_sha"] == tag
            and h["data_sha"] == m["data_sha256"]
            and h["task"] == "keyword_presence"
        )
        assert h["best"] == max(
            json.loads((f / "epochs.json").read_text()), key=ranking
        )
        ix = np.flatnonzero(d["split"] == 2)
        y = d["y"][ix]
        p = score(net, d, ix)
        swap = rearrange(rows, d["lookup"])[ix]
        q = score(net, d, ix, swap)
        r = df.iloc[ix][["ticker", "D"]].copy()
        r["topic_label"] = y
        r["prob_topic"] = p
        r["prob_with_swapped_text"] = q
        r.to_csv(f / "test_topics.csv", index=False)
        a = dayperm(net, d, df, ix)
        tr = np.flatnonzero(d["split"] == 0)
        ids = d["lookup"]
        novel = ~(np.isin(ids[ix], np.unique(ids[tr])) & (ids[ix] > 0)).any(1) & (
            ids[ix, 0] > 0
        )
        te = []
        for sub, keep in [("all", np.ones(len(ix), bool)), ("unseen_vectors", novel)]:
            own = stats(y[keep], p[keep])
            other = stats(y[keep], q[keep])
            ci = blockci(
                df.D.values[ix[keep]],
                crossentropy(y[keep], q[keep]) - crossentropy(y[keep], p[keep]),
            )
            te.append(
                dict(
                    dataset=ds,
                    subset=sub,
                    n=own["n"],
                    positive=own["up"],
                    epoch=h["best"]["epoch"],
                    train_rate=d["y"][tr].mean(),
                    acc=own["acc"],
                    mcc=own["mcc"],
                    auc=own["auc"],
                    swapped_auc=other["auc"],
                    gain=ci[0],
                    lo=ci[1],
                    hi=ci[2],
                    perm_N=a["eligible"] if sub == "all" else "",
                    corrected_p=a["bonferroni_p"] if sub == "all" else "",
                )
            )
        tests.extend(te)
        print(ds, te[0], flush=True)
    pd.DataFrame(tests).to_csv(out / "summary.csv", index=False)


def readable(out, dir_models):
    # Fixed linear probes on frozen text features. Compare the same classes across all encoders.
    result = []
    for ds in DS:
        d, rows, meta, tag = topic(ds)
        df = pd.DataFrame(rows)
        tr = np.flatnonzero(d["split"] == 0)
        te = np.flatnonzero(d["split"] == 2)
        look = d["lookup"]
        ix = np.arange(len(rows))
        absret = df.ret.astype(float).abs().values
        thresh = np.median(absret[tr])
        labels = dict(
            topic=d["y"],
            large_move=(absret > thresh).astype(int),
            up=df.y.astype(int).values,
        )
        tr = tr[look[tr, 0] > 0]
        te = te[
            ~(np.isin(look[te], np.unique(look[tr])) & (look[te] > 0)).any(1)
            & (look[te, 0] > 0)
        ]
        gte = np.zeros((len(rows), 1024), "f")
        for j in range(10):
            gte += d["vectors"][look[:, j]].astype("f")
        gte /= np.maximum((look != 0).sum(1), 1)[:, None]
        torch.manual_seed(0)
        nets = {
            "initial": AgentPEN(Config(residual=False)).eval(),
            "direction": restore(dir_models / ds / "joint")[0],
            "keyword_control": restore(out / ds)[0],
        }
        for name, net in nets.items():
            if name == "initial":
                net.fusion.center.copy_(nets["direction"].fusion.center)
                net.fusion.scale.copy_(nets["direction"].fusion.scale)
        x = {"pretrained": gte}
        x.update(
            {k: score(n, d, ix, no_price=True, repr_only=True) for k, n in nets.items()}
        )
        for key, z in x.items():
            z = z.astype("d") - z[tr].astype("d").mean(0)
            z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-7)
            for name, t in labels.items():
                reg = LogisticRegression(C=1.0, max_iter=500, random_state=0)
                reg.fit(z[tr], t[tr])
                assert reg.n_iter_[0] < 500
                prob = reg.predict_proba(z[te])[:, 1]
                result.append(
                    dict(
                        dataset=ds,
                        n=len(te),
                        features=key,
                        task=name,
                        threshold_pct=thresh if name == "large_move" else "",
                        auc=roc_auc_score(t[te], prob),
                    )
                )
    pd.DataFrame(result).to_csv(out / "frozen_readout.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--readout", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.extract:
        extract(a.extract)
    if a.readout:
        readable(a.out, a.readout)
    else:
        train_controls(a.out, a.check)
