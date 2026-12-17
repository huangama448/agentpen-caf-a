# Codex: isolated synthetic fixtures, never used as empirical scores.
import sys
import numpy as np
import pandas as pd
import pytest
from scripts import run_c7, run_local_queue, local_report, prepare_b4_reference
from scripts.c_pipeline import (
    plan,
    preflight,
    read,
    sha,
    atomic_json,
    MAIN,
    VIEWS,
    aligned,
    random_complexity,
    check_signal,
)
from scripts.build_gte_manifest import inspect_market, MODELS, headline_fingerprint, verify
from scripts.smoke_c import fixture_frames


def fixture(art, scope="subset"):
    gte = {}
    spec = dict(scope=scope, version="SYNTHETIC_TEST_ONLY", markets={})
    for m, (model, rev) in MODELS.items():
        d = art / m
        emb = d / "emb"
        emb.mkdir(parents=True)
        h, x = fixture_frames(m, 4)
        h.to_parquet(d / "headlines.parquet")
        for name in VIEWS:
            x.to_parquet(d / name)
        for suffix, rho in [("", 0.5), ("_rho0", 0)]:
            random_complexity(h, 42, rho).to_parquet(d / ("complexity" + suffix + ".parquet"))
        np.save(emb / "gte.npy", np.eye(len(h), 1024, dtype=np.float32))
        atomic_json(emb / "hid_index.json", dict(zip(h.hid, range(len(h)))))
        fp = headline_fingerprint(h)
        ident = dict(
            model=model,
            requested_revision=rev,
            resolved_revision=rev,
            model_dtype="float32",
            max_length=512,
            pooling="attention-mask mean pooling then L2",
            dimension=1024,
            dtype="float32",
            rows=len(h),
            headline_hid_text_sha256=fp,
        )
        atomic_json(
            emb / "gte_meta.json", dict(status="complete", completed_rows=len(h), identity=ident)
        )
        gte[m] = inspect_market(art, m)
        spec["markets"][m] = dict(
            counts=x.split.value_counts().to_dict(),
            headline_hid_text_sha256=fp,
            sha256={n: sha(d / n) for n in VIEWS},
        )
    atomic_json(art / "manifest.json", spec)
    atomic_json(art / "gte.json", gte)
    return gte


def test_counts():
    jobs = plan("full", range(3))
    assert len(jobs) == 42 and sum(j["market"] == "US" for j in jobs) == 24
    assert all(j["market"] == "US" and j["model"] in MAIN for j in jobs if "test" in j["splits"])
    assert len(plan("full", range(3), c7=True)) == 6
    assert len(plan("subset", [0])) == 12


@pytest.mark.parametrize(
    "case", ["dup", "text", "index", "matrix", "revision", "rho", "random", "sid", "y"]
)
def test_reject(tmp_path, case):
    gte = fixture(tmp_path)
    d = tmp_path / "US"
    emb = d / "emb"
    h, x = fixture_frames("US", 4)
    with pytest.raises((ValueError, FileNotFoundError)):
        if case == "dup":
            h.loc[0, "hid"] = h.hid[1]
        elif case == "text":
            h.loc[1, "text"] = "changed"
        elif case == "index":
            ids = list(h.hid)
            ids.reverse()
            atomic_json(emb / "hid_index.json", dict(zip(ids, range(len(h)))))
        elif case == "matrix":
            np.save(emb / "gte.npy", -np.load(emb / "gte.npy"))
        elif case == "revision":
            p = emb / "gte_meta.json"
            meta = read(p)
            meta["identity"]["resolved_revision"] = "main"
            atomic_json(p, meta)
        elif case == "rho":
            (d / "complexity_rho0.parquet").unlink()
            preflight(tmp_path, "US", "subset", gte, False)
        elif case == "random":
            check_signal(random_complexity(h), h, False)
        else:
            v = x[x.split == "val"].copy()
            v.loc[v.index[0], case] = "wrong" if case == "sid" else 1
            aligned(v, x.set_index("sid").sort_index(), "val")
        if case in ("dup", "text"):
            h.to_parquet(d / "headlines.parquet")
        verify(tmp_path, "US", gte)


def test_b4(tmp_path):
    fixture(tmp_path)
    path = tmp_path / "B4_US.json"
    atomic_json(path, dict(B4_val=dict(n=4, acc=1, mcc=1, f1=1, up_ratio=0.5), B4_think_val={}))
    x = pd.read_parquet(tmp_path / "US/samples.parquet").query("split=='val'")
    pred = tmp_path / "B4_US_val.csv"
    x.assign(prediction=x.y)[["sid", "y", "prediction"]].iloc[::-1].to_csv(pred, index=False)
    meta = read(tmp_path / "manifest.json")
    meta["markets"]["US"].update(
        samples_sha256=sha(tmp_path / "US/samples.parquet"),
        sha256_b4=sha(path),
        predictions={"val": sha(pred)},
    )
    src = tmp_path / "src"
    src.mkdir()
    path.rename(src / path.name)
    pred.rename(src / pred.name)
    meta["markets"]["US"]["sha256"] = meta["markets"]["US"]["sha256_b4"]
    atomic_json(src / "manifest.json", meta)
    assert prepare_b4_reference.adapt(src, tmp_path, "subset", "US", "val")["mode"] == "recomputed"
    meta["version"] = "old"
    atomic_json(src / "manifest.json", meta)
    with pytest.raises(ValueError):
        prepare_b4_reference.adapt(src, tmp_path, "subset", "US", "val")


def test_integration(tmp_path, monkeypatch):
    import torch

    torch.set_num_threads(2)
    art = tmp_path / "art"
    fixture(art)
    c7 = tmp_path / "c7"
    root = tmp_path / "main"
    common = [
        "test",
        "--scope",
        "subset",
        "--artifact-root",
        str(art),
        "--device",
        "cpu",
        "--output-root",
    ]
    monkeypatch.setattr(sys, "argv", common + [str(c7), "--manifest", str(art / "gte.json")])
    run_c7.main()
    monkeypatch.setattr(sys, "argv", common + [str(root), "--c7-root", str(c7)])
    run_local_queue.main()
    first = read(root / "active.json")["runs"]
    assert len(first) == 12 and not list(root.rglob("test_predictions.csv"))
    (root / first["0"] / "best.pt").unlink()
    run_local_queue.main()
    second = read(root / "active.json")["runs"]
    assert [k for k in first if first[k] != second[k]] == ["0"]
    monkeypatch.setattr(sys, "argv", common[:5] + ["--root", str(root)])
    local_report.main()
    out = next(root.glob("report_*"))
    for m in MODELS:
        assert len(pd.read_csv(out / (m + "_val") / "significance.csv")) == 5
        assert "acc_std" not in pd.read_csv(out / (m + "_val") / "summary.csv")


def test_full_split_and_vote(tmp_path, monkeypatch):
    import torch

    torch.set_num_threads(2)
    art = tmp_path / "art"
    fixture(art, "full")
    c7 = tmp_path / "c7"
    root = tmp_path / "main"
    common = ["test", "--scope", "full", "--artifact-root", str(art), "--device", "cpu", "--output-root"]
    monkeypatch.setattr(sys, "argv", common + [str(c7), "--manifest", str(art / "gte.json")])
    run_c7.main()
    monkeypatch.setattr(sys, "argv", common + [str(root), "--c7-root", str(c7)])
    run_local_queue.main()
    assert len(list(root.rglob("test_predictions.csv"))) == 18
    assert not list((root / "CN").rglob("test_predictions.csv"))
    monkeypatch.setattr(sys, "argv", common[:5] + ["--root", str(root)])
    local_report.main()
    out = next(root.glob("report_*"))
    for name, n in [("US_val", 14), ("US_test", 10), ("CN_val", 10)]:
        assert len(pd.read_csv(out / name / "significance.csv")) == n
