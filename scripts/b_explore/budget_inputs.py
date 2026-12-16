"""Load immutable A scores and B v2 handoff data. No model execution or training."""

import hashlib
import io
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "bc_inputs"
A_REF = "3675d1d95a12df9dcf867b5eb83c362e12ea063b"
B_REF = "f54102077ed572036d00618d9bd8b0ee7c164877"
RELEASE = "b-complexity-v2"
MANIFEST_SHA = "a0978dcd83307e4d2e5d418ab67156fe7bdcd6ccc3b0e222b43886013a615ce5"
ZIP_SHA = {
    "US": "583ba549bca4c3817f20c08bc42d10bbd4835155244363deff0b09d637d604a7",
    "CN": "8a4e4d36b3f7b721deac49a36e39d2df5eef12a0ce74f54fb716237d60813ebd",
}
# Full corpus, successful calls, D-valid main, D-valid extension, reported
# rounded truncation rate among selected titles (docs/b_handoff.md, section 2).
SIZES = {"US": (670123, 25280, 2282, 7934, 0.242), "CN": (1340717, 61665, 2298, 7993, 0.079)}
METHODS = ("surface", "gte", "lr_L27", "mlp_L27")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def frozen(name):
    return git("show", A_REF + ":results/probe_ext/" + name)


def indexed(df, market):
    ids = df["hid"]
    require(ids.notna().all() and ids.str.fullmatch(market + r"_[0-9]+").all(), market + " invalid hid")
    return df.set_index("hid", verify_integrity=True)


def cohort(market, retest=False):
    """Join on hid before restricting both targets to the same D-valid titles."""

    def read(target):
        name = "retest_" + market + "_" + target if retest else f"{market}_{target}_L27_on_{market}"
        return indexed(
            pd.read_csv(io.BytesIO(frozen("preds/" + name + ".csv")), float_precision="round_trip"),
            market,
        )

    d, f = read("D"), read("flip")
    n, valid = (8000, SIZES[market][3]) if retest else (2300, SIZES[market][2])
    require(len(f) == n and len(d) == valid and d.index.isin(f.index).all(), market + " cohort size")
    both = f.loc[d.index]
    require(
        d.split.equals(both.split) and d.confidence.equals(both.confidence), market + " D/flip mismatch"
    )
    x = d[["split", "confidence"]].copy()
    x["highD"] = d.y
    x["flip"] = both.y
    if retest:
        require(d.probe.equals(both.probe), market + " different v2 scores")
        x["probe"] = d.probe
    else:
        manifest = json.loads(frozen("handoff_validation.json"))["exports"]
        for target in ("D", "flip"):
            for method in METHODS:
                b = frozen(f"preds/{method}_{target}_{market}.parquet")
                (meta,) = [
                    r
                    for r in manifest
                    if (r["market"], r["target"], r["method"]) == (market, target, method)
                ]
                require(hashlib.sha256(b).hexdigest() == meta["sha256"], "A score SHA-256 mismatch")
                q = indexed(pd.read_parquet(io.BytesIO(b)), market)
                require(
                    q.index.equals(f.index) and len(q) == meta["rows"] and q.score.between(0, 1).all(),
                    method + " score alignment",
                )
                x[method + "_" + target] = q.loc[x.index, "score"]
    require(
        x[["highD", "flip"]].isin([0, 1]).all().all() and x.confidence.between(0, 1).all(),
        market + " invalid labels/scores",
    )
    require(
        x.split.isin(["train", "val"]).all()
        and np.isfinite(x.drop(columns="split").to_numpy(float)).all(),
        market + " missing values",
    )
    return x.sort_index()


def fetch(name, digest):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        url = f"https://github.com/huangama448/agentpen-caf-a/releases/download/{RELEASE}/{name}"
        print("Download", name, flush=True)
        tmp = CACHE / (name + ".tmp")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as f:
                    shutil.copyfileobj(response, f)
                require(sha(tmp) == digest, "Downloaded file failed SHA-256: " + name)
                tmp.replace(path)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
            finally:
                tmp.unlink(missing_ok=True)
    require(sha(path) == digest, "Cached file failed SHA-256: " + name)
    return path


def package(market):
    name = f"B_handoff_{market}.zip"
    dest = CACHE / name
    if not dest.exists():
        parts = json.loads(fetch("B_release_parts.json", MANIFEST_SHA).read_bytes())["parts"]
        tmp = CACHE / (name + ".assembling")
        with tmp.open("wb") as out:
            for row in sorted(parts, key=lambda r: r["file"]):
                if row["target"] == name:
                    with fetch(row["file"], row["sha256"]).open("rb") as part:
                        shutil.copyfileobj(part, out)
        require(sha(tmp) == ZIP_SHA[market], "B assembly failed SHA-256")
        tmp.replace(dest)
    require(sha(dest) == ZIP_SHA[market], market + " B package failed SHA-256")
    return dest


def actual(market, with_scores=False):
    """Count batch calls, final quota and successful Q1 separately."""
    n, success, _, _, trunc = SIZES[market]
    with ZipFile(package(market)) as z:
        cols = ["hid", "called"]
        if with_scores:
            cols += ["p0_up", "p0_down", "p0_unc", "d_hat"]
        data = pd.read_parquet(
            io.BytesIO(z.read(f"artifacts/{market}/complexity.parquet")), columns=cols
        )
        logs = [
            json.loads(z.read(key))
            for key in sorted(z.namelist())
            if key.startswith("logs/cost/main/") and "_think_budget_" in key
        ]
    require(
        len(data) == n
        and data.hid.notna().all()
        and data.hid.is_unique
        and data.hid.str.fullmatch(market + r"_[0-9]+").all(),
        market + " invalid call IDs",
    )
    require(
        data.called.isin([0, 1]).all() and data.called.sum() == success, market + " invalid successes"
    )
    require(
        logs
        and all(
            r["finished"]
            and r["market"] == market
            and r["step"] == "think_budget"
            and r["n_headlines"] == n
            and r["rho"] == 0.05
            for r in logs
        ),
        market + " incomplete cost log",
    )
    (selected,) = {r["n_selected"] for r in logs}
    baseline = pd.read_csv(io.BytesIO(git("show", B_REF + ":docs/b15/llm_cost.csv")))
    (row,) = baseline[(baseline.market == market) & (baseline.step == "think_budget")].to_dict("records")
    for key in ("n_items", "n_calls", "in_tokens", "out_tokens", "seconds"):
        require(abs(sum(r[key] for r in logs) - row[key]) < 1e-6, market + " batch sum mismatch " + key)
    require(success <= selected <= row["n_calls"], market + " invalid counts")
    row.update(
        n_batches=len(logs),
        n_headlines=n,
        final_selected=selected,
        successful=success,
        selected_fallback=selected - success,
        success_fraction=success / n,
        selected_truncation_reported=trunc,
        call_reduction_vs_one_per_title=1 - row["n_calls"] / n,
    )
    print(
        market,
        "v2 batches",
        len(logs),
        "calls",
        row["n_calls"],
        "selected",
        selected,
        "success",
        success,
        "titles",
        n,
    )
    return data, row


def call_table(data, market):
    # Failed attempts and unselected titles share called=0. Do not infer which.
    return data[["hid", "called"]].assign(
        market=market,
        source_version=RELEASE,
        selected=np.where(data.called == 1, "1", ""),
        truncated="",
        token_count="",
    )


def audit(market, data, main, retest):
    """Recompute A's old-set labels from B; confirm v2 probe and P0 for both sets."""
    with ZipFile(package(market)) as z:
        lab = indexed(
            pd.read_parquet(io.BytesIO(z.read(f"artifacts/{market}/llm/main/labels.parquet"))), market
        )
    require(
        len(lab) == 2300 and set(lab.index[lab.D.notna()]) == set(main.index),
        market + " old cohort mismatch",
    )
    require(not retest.index.isin(lab.index).any(), market + " main/extension overlap")
    labels = lab.loc[main.index]
    require(labels.split.equals(main.split), market + " split mismatch")
    p, q = [
        labels[[mode + "_" + k for k in ("up", "down", "unc")]].to_numpy(float) for mode in ("P", "Q")
    ]
    require(
        all((a >= 0).all() and np.allclose(a.sum(1), 1, atol=1e-5) for a in (p, q)),
        market + " invalid distribution",
    )
    threshold, op, *_ = json.loads(frozen("probe_ext.json"))["rules"][market]["D"]
    require(
        op == ">" and np.array_equal(labels.D > threshold + 1e-6, main.highD),
        market + " high-D mismatch",
    )
    require(np.array_equal(p.argmax(1) != q.argmax(1), main.flip), market + " flip mismatch")
    lookup = data.set_index("hid")
    for x in (main, retest):
        p0 = lookup.loc[x.index, ["p0_up", "p0_down", "p0_unc"]].to_numpy(float)
        require(
            np.allclose(p0.sum(1), 1, atol=1e-5)
            and np.allclose(1 - p0.max(1), x.confidence, atol=1e-12, rtol=0),
            market + " P0 mismatch",
        )
    require(
        np.allclose(lookup.loc[retest.index, "d_hat"], retest.probe, atol=1e-12, rtol=0),
        market + " v2 probe mismatch",
    )
    require(labels.think_tokens_mean.between(0, 768).all(), market + " token counts")
    print(market, "B-v2 D/flip and A scores matched; P0 and retest probe verified")
    return labels.think_tokens_mean
