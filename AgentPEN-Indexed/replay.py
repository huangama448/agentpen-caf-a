"""Recalculate held-out probabilities locally using a downloaded CPU checkpoint."""

from pathlib import Path
import argparse, csv, json
import numpy as np
import torch
from model import AgentPEN
from verify import check


def replay(folder):
    root = Path(__file__).resolve().parent
    info = check(root, folder)
    ds = info["dataset"]
    with np.load(root / "bundles" / (ds + ".npz"), allow_pickle=False) as data:
        prices, vecs, ix, split = [data[n] for n in ["price", "vectors", "lookup", "split"]]
    torch.set_num_threads(2)
    model = AgentPEN()
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    with (folder / "predictions.csv").open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    with (root / "inputs" / (ds + "_diagnostic_keys.csv")).open(encoding="utf-8-sig") as f:
        keys = list(csv.DictReader(f))
    saved = {(r["ticker"], r["D"]): float(r["p_up"]) for r in records}
    batches = []
    original = []
    with torch.no_grad():
        for s in [1, 2]:
            indices = np.flatnonzero(split == s)
            for start in range(0, len(indices), info["micro"]):
                rows = indices[start : start + info["micro"]]
                lut = ix[rows]
                p = model.predict(
                    torch.from_numpy(prices[rows]),
                    torch.from_numpy(vecs[lut]).float(),
                    torch.from_numpy(lut != 0),
                )[0]
                batches.extend(p[:, 1].cpu().numpy().tolist())
                original.extend([saved[keys[i]["ticker"], keys[i]["D"]] for i in rows])
    a = np.asarray(original)
    b = np.asarray(batches)
    err = float(np.max(abs(a - b)))
    changed = int(((a > 0.5) != (b > 0.5)).sum())
    assert err < 1e-5 and changed == 0
    result = {
        "dataset": ds,
        "n": len(a),
        "max_abs_prob_error": err,
        "changed_decisions": changed,
        "remote_weights": info["weights_sha256"],
        "replay_pytorch": str(torch.__version__),
    }
    print(result)
    (folder / "independent_replay.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    replay(ap.parse_args().folder)
