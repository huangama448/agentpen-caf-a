"""US validation-only C-7. Run from project root with python -m scripts.run_c7."""
import json
from pathlib import Path
from eval.train import (DEFAULTS, DailyDirectionAuxiliary, model_for, run, seed_everything,
                        torch, fingerprint, write_json)
from scripts.make_random_complexity import random_complexity
import pandas as pd

def paired(seed):
    models = []
    for name in ("B2", "CAF"):
        seed_everything(seed)
        models.append(DailyDirectionAuxiliary(model_for(dict(DEFAULTS, model=name))))
    a, b = [m.state_dict() for m in models]
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)

def legacy():
    root = Path("results/C7/US")
    root.mkdir(exist_ok=True, parents=True)
    random_path = Path("results/RANDOM_C/US/complexity.parquet")
    headlines = Path("artifacts/US/headlines.parquet")
    reference = random_complexity(pd.read_parquet(headlines), seed=2026)
    if not random_path.exists():
        random_path.parent.mkdir(exist_ok=True, parents=True)
        reference.to_parquet(random_path, index=False)
        write_json(random_path.parent/"SYNTHETIC_ONLY.json", dict(seed=2026, kind="random_complexity"))
    pd.testing.assert_frame_equal(reference, pd.read_parquet(random_path), check_exact=True)
    del reference
    manifest = json.loads(Path("docs/c_delivery_manifest.json").read_text(encoding="utf8"))
    for item in manifest["artifacts"]["US"]:
        if fingerprint(item["path"]) != item["sha256"]:
            raise ValueError(item["path"])
    for seed in range(3):
        paired(seed)
        for model in ("B2", "CAF"):
            tag = f"{model}_{seed}"
            out = root/tag
            if (out/"metrics.json").exists():
                continue
            print("Starting", tag, flush=True)
            config = dict(model=model, seed=seed, experiment="C7_random_"+model,
                          output_root=root.as_posix(), device="cuda", cache_batches=True,
                          auxiliary_daily_direction_weight=.5, random_signal_seed=2026,
                          complexity_file="../../results/RANDOM_C/US/complexity.parquet")
            folder = run(config, validation_only=True)
            folder.rename(out)
            print((out/"metrics.json").read_text(), flush=True)

# Codex: keep the historical manifest check explicitly opt-in.
def main():
    import sys
    if sys.argv[1:] == ["--legacy"]:
        legacy()
    else:
        from scripts.c_pipeline import execute
        execute(paired)


if __name__ == "__main__":
    main()
