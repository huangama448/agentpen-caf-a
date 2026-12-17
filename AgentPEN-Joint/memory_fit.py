"""Persistent memory sensitivity at fixed sample keys. Never select between runs on test."""

from experiment import *
from evidence import assess
import pandas as pd


def persistent(ds):
    base = HERE / "memory"
    old, keys, _ = getdata(ds)
    path = base / f"{ds}.npz"
    k = base / f"{ds}_keys.csv"
    chosen = base / f"{ds}_chosen.parquet"
    m = json.loads((base / f"{ds}.json").read_text())
    assert (
        m["persistent_memory"]
        and sha(path) == m["data_sha256"]
        and sha(k) == m["keys_sha256"]
        and sha(chosen) == m["chosen_sha"]
    )
    with np.load(path, allow_pickle=False) as arr:
        data = dict(arr)
    with k.open() as f:
        rows = list(csv.DictReader(f))
    for field in ["price", "valid", "split", "y"]:
        assert np.array_equal(old[field], data[field])
    for a, b in zip(keys, rows, strict=True):
        assert all(a[x] == b[x] for x in a if x != "selected")
    ch = pd.read_parquet(chosen)
    assert np.array_equal(np.argwhere(data["lookup"] != 0), ch[["sample", "slot"]])
    end = pd.to_datetime(pd.DataFrame(rows)["T"].values[ch["sample"]])
    start = pd.to_datetime(ch.assigned)
    assert (
        (ch.file_date < ch.assigned).all()
        and (start <= end).all()
        and (start + pd.to_timedelta(ch.duration, unit="D") >= end).all()
    )
    return data, rows, m


def run_check(out, threads, replay_only):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not replay_only:
        for phase in ["fit", "test"]:
            for ds in DS:
                data, rows, meta = persistent(ds)
                for arm in ARMS:
                    f = out / ds / arm
                    d = arm_data(arm, data, rows)
                    print(phase, ds, arm, flush=True)
                    if phase == "fit":
                        fit(ds, d, meta, f, 0, 12, Config(residual=False))
                        info = json.loads((f / "fit.json").read_text())
                        info.update(
                            arm=arm,
                            experiment_sha=sha(HERE / "experiment.py"),
                            driver_sha=sha(Path(__file__)),
                        )
                        write(f / "fit.json", info)
                    else:
                        info = json.loads((f / "fit.json").read_text())
                        assert info["driver_sha"] == sha(Path(__file__))
                        test(f, d, rows)
                        result = json.loads((f / "result.json").read_text())
                        result.update(arm=arm)
                        write(f / "result.json", result)
    blocks = [assess(ds, out, False, loader=persistent) for ds in DS]
    for k, name in enumerate(
        ["metrics", "replay", "paired_gains", "same_day", "older_text"]
    ):
        allrows = [r for s in blocks for r in (s[k] if k <= 2 else [s[k]])]
        pd.DataFrame(allrows).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--replay-only", action="store_true")
    a = parser.parse_args()
    run_check(a.out, a.threads, a.replay_only)
