"""Integrity of the delivered files and agreement of saved runs with the frozen inputs."""

import hashlib, json, csv
from pathlib import Path

H = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify():
    manifest = H / "SHA256SUMS.txt"
    records = manifest.read_text().splitlines()
    for line in records:
        sha, name = line.split("  ", 1)
        path = H / name
        assert path.resolve().is_relative_to(H) and digest(path) == sha, name
    print("SHA256 OK", len(records))
    total = 0
    arms = ["joint", "price", "text", "swapped"]
    for result, inputs in [
        ("results", "data"),
        ("memory/results", "memory"),
        ("residual", "data"),
        ("retrospective/results", "retrospective"),
    ]:
        for ds in json.loads((H / "paper.json").read_text()):
            folder = H / inputs
            m = json.loads((folder / f"{ds}.json").read_text())
            assert digest(folder / f"{ds}.npz") == m["data_sha256"]
            assert digest(folder / f"{ds}_keys.csv") == m["keys_sha256"]
            if inputs == "retrospective":
                assert digest(H / "inverse/best.csv") == m["best_sha"]
            else:
                assert digest(folder / f"{ds}_chosen.parquet") == m["chosen_sha"]
            for arm in arms:
                root = H / result / ds / arm
                info = json.loads((root / "fit.json").read_text())
                r = json.loads((root / "result.json").read_text())
                assert (
                    info["arm"] == r["arm"] == arm
                    and info["seed"] == 0
                    and info["epochs"] == 12
                )
                assert info["model_sha"] == digest(H / "model.py") and info[
                    "train_sha"
                ] == digest(H / "train.py")
                assert info["experiment_sha"] == digest(H / "experiment.py")
                assert (
                    info["data_sha"] == m["data_sha256"]
                    and info["keys_sha"] == m["keys_sha256"]
                )
                assert info["weight_sha"] == digest(root / "best.pt")
                assert info["config"]["residual"] == (result == "residual")
                assert r["pred_sha"] == digest(root / "predictions.csv")
                total += 1
        print("verified", result)
    for ds in json.loads((H / "paper.json").read_text()):
        root = H / "control" / ds
        f = json.loads((root / "fit.json").read_text())
        assert (
            f["task"] == "keyword_presence"
            and f["weight_sha"] == digest(root / "best.pt")
            and f["topic_labels_sha"] == digest(H / "audit" / f"{ds}_topics.parquet")
        )
        total += 1
    assert total == 51
    print("verified", total, "models")


if __name__ == "__main__":
    verify()
