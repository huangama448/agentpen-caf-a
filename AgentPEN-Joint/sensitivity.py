"""Supplemental price skip-connection sensitivity. Never select between runs on test."""

from experiment import *
from evidence import assess
import pandas as pd


def run_check(out, threads, replay_only):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not replay_only:
        for phase in ["fit", "test"]:
            for ds in DS:
                data, rows, meta = getdata(ds)
                for arm in ARMS:
                    f = out / ds / arm
                    d = arm_data(arm, data, rows)
                    print(phase, ds, arm, flush=True)
                    if phase == "fit":
                        fit(ds, d, meta, f, 0, 12, Config(residual=True))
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
    blocks = [assess(ds, out, False, residual=True) for ds in DS]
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
