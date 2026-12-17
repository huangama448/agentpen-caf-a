# Codex 辅助编写，校验当前计划并按市场、划分和种子输出。人工复核见 README_C。
import argparse
import time
from pathlib import Path
import pandas as pd
from scripts.c_pipeline import (
    MAIN,
    TEXT,
    read,
    sha,
    atomic_json,
    require,
    preflight,
    code_hash,
    validate_run,
    aligned,
)
from eval.metrics import predictions_metrics, majority_vote, compare_predictions


def table(dest, frames, b4):
    dest.mkdir(parents=True)
    metrics = ["acc", "mcc", "f1", "predicted_up_ratio"]
    seeds, summary, tests = [], [], []
    paired = {}
    for model, group in frames.items():
        values = []
        for seed, x in sorted(group.items()):
            score = predictions_metrics(x.y, x.prediction)
            values.append(score)
            seeds.append(dict(model=model, seed=seed, **score))
        df = pd.DataFrame(values)
        row = dict(
            model=model, n=score["samples"], seeds=len(values), degenerate=df.degenerate_warning.any()
        )
        for k in metrics:
            row[k + "_mean"] = df[k].mean()
            if len(values) > 1:
                row[k + "_std"] = df[k].std()
        summary.append(row)
        if 0 in group:
            paired.setdefault("seed0", {})[model] = group[0]
        if set(group) == {0, 1, 2}:
            x = majority_vote(list(group.values()))
            paired.setdefault("vote", {})[model] = x
            seeds.append(dict(model=model, seed="vote", **predictions_metrics(x.y, x.prediction)))
    if b4:
        summary.append(
            dict(
                model="B4",
                seeds=0,
                n=b4["n"],
                acc_mean=b4["acc"],
                mcc_mean=b4["mcc"],
                f1_mean=b4["f1"],
                predicted_up_ratio_mean=b4["up_ratio"],
                source=b4["mode"],
                degenerate=not 0.15 <= b4["up_ratio"] <= 0.85,
            )
        )
    for method, g in paired.items():
        for candidate, refs in [("CAF", ["B2", "B6", "B7", "A6", "A7"]), ("B2", TEXT)]:
            for ref in refs:
                if ref in g and candidate in g:
                    tests.append(
                        dict(
                            baseline=ref,
                            candidate=candidate,
                            method=method,
                            **compare_predictions(g[ref], g[candidate])
                        )
                    )
    for name, rows in [("seeds", seeds), ("summary", summary), ("significance", tests)]:
        if rows:
            pd.DataFrame(rows).to_csv(dest / (name + ".csv"), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scope", choices=["subset", "full"], required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--artifact-root", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--models", nargs="+", choices=MAIN + TEXT)
    a = p.parse_args()
    state = read(a.root / "active.json")
    require(
        state["scope"] == a.scope and not state["c7"] and state["code"] == code_hash(), "plan identity"
    )
    out = a.root / ("report_" + str(time.time_ns()))
    out.mkdir()
    status = dict(scope=a.scope, missing=[], B4={}, runs=state["runs"])
    for m in ("US", "CN"):
        groups = {}
        base = None
        for i, j in enumerate(state["jobs"]):
            if (
                j["market"] != m
                or (a.seeds and j["seed"] not in a.seeds)
                or (a.models and j["model"] not in a.models)
            ):
                continue
            if str(i) not in state["runs"]:
                status["missing"].append(j)
                continue
            if base is None:
                data, base = preflight(a.artifact_root, m, a.scope, state["gte"], False)
            folder = a.root / state["runs"][str(i)]
            rec = read(folder / "receipt.json")
            key = dict(
                job=j,
                inputs=data,
                c7=False,
                **{k: state[k] for k in ("scope", "config", "device", "code")}
            )
            require(rec["key"] == key and rec["files"] == validate_run(folder, j, base), "stale result")
            for s in j["splits"]:
                x = pd.read_csv(folder / (s + "_predictions.csv"), dtype={"ticker": str, "T": str})
                groups.setdefault(s, {}).setdefault(j["model"], {})[j["seed"]] = aligned(x, base, s)
        for s, frames in groups.items():
            name = m + "_" + s
            path = a.root / "reference" / ("B4_" + name + ".json")
            try:
                require(read(path.parent / "status.json")[path.name] == sha(path), "B4 unverified")
                b = read(path)
                require(
                    (b["market"], b["split"], b["scope"], b["version"])
                    == (m, s, a.scope, data["version"])
                    and b["samples_sha256"] == sha(a.artifact_root / m / "samples.parquet"),
                    "B4 batch",
                )
                status["B4"][name] = b["mode"]
            except (OSError, KeyError, ValueError, TypeError) as e:
                b = None
                status["B4"][name] = "not included: " + str(e)
            table(out / name, frames, b)
    atomic_json(out / "status.json", status)
    print(out, status)
    require(status["B4"] and not status["missing"], "incomplete plan, see status.json")


if __name__ == "__main__":
    main()
