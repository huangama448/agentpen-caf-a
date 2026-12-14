"""A-9: build, audit and package formal data after manual B-v2 transfer.

No network access or synthetic fallback. Default command only reports readiness.
Source archives and C code must be reviewed separately before integration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data.build_dataset import (SAMPLE_SCHEMA, check_no_leak, check_paired_cohort,
                                main as build_main, validate_headlines,
                                validate_p0, validate_relevance, write_json)

MARKETS = ("US", "CN")
VIEWS = ("samples.parquet", "samples_b3.parquet", "samples_b5.parquet")
CODE_FILES = ("data/build_dataset.py", "scripts/finalize_a_samples.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(root: Path, path: Path) -> dict:
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
            "sha256": sha256(path)}


def git_snapshot(root: Path) -> dict:
    def command(*args):
        try:
            return subprocess.check_output(["git", "-C", str(root), *args],
                                           stderr=subprocess.DEVNULL, text=True, encoding="utf-8").strip()
        except (OSError, subprocess.SubprocessError):
            return None
    top = command("rev-parse", "--show-toplevel")
    if top is None or Path(top).resolve() != root.resolve():
        return {"head": None, "branch": None, "dirty": None, "status": None,
                "note": "Project root is not the Git root; no generating commit is asserted."}
    status = command("status", "--porcelain")
    return {"head": command("rev-parse", "HEAD"), "branch": command("branch", "--show-current"),
            "dirty": None if status is None else bool(status), "status": status,
            "note": "HEAD is only a base reference when dirty; exact executed source hashes are included."}


def input_paths(root: Path, market: str) -> list[Path]:
    return [root / "artifacts" / market / name for name in ("headlines.parquet", "prices.parquet")] + [
        root / "complexity" / f"{market}_{name}.parquet" for name in ("relevance", "p0")]


def readiness(root: Path) -> dict:
    report = {"expected_b_release": "b-complexity-v2", "markets": {}}
    for market in MARKETS:
        required = input_paths(root, market)
        emb = [root / "artifacts" / market / "emb" / name for name in ("gte.npy", "hid_index.json")]
        report["markets"][market] = {
            "ready_for_formal_samples": all(p.is_file() for p in required),
            "missing_for_formal_samples": [p.relative_to(root).as_posix() for p in required if not p.is_file()],
            "ready_for_embedding_validation": all(p.is_file() for p in emb),
            "missing_embeddings": [p.relative_to(root).as_posix() for p in emb if not p.is_file()],
            "formal_views_present": {name: (root / "artifacts" / market / name).is_file() for name in VIEWS}}
    report["caf_code_present"] = (root / "models/caf.py").is_file()
    report["c_interface_checker_present"] = (root / "scripts/check_interface.py").is_file()
    report["warning"] = "Presence is not acceptance. Validate transferred files and release SHA256 before use."
    return report


def verify_market(root: Path, market: str) -> dict:
    out = root / "artifacts" / market
    headlines = pd.read_parquet(out / "headlines.parquet")
    validate_headlines(headlines, market)
    scored = validate_relevance(headlines, pd.read_parquet(root / "complexity" / f"{market}_relevance.parquet"))
    p0 = validate_p0(headlines, pd.read_parquet(root / "complexity" / f"{market}_p0.parquet"))
    rel = scored.set_index("hid").relevance.to_dict()
    dates = headlines.set_index("hid")["date"].to_dict()
    confidence = p0.set_index("hid")
    confidence = (confidence.p0_up - confidence.p0_down).abs().to_dict()
    frames, reports = {}, {}
    for name in VIEWS:
        path = out / name
        if not pq.read_schema(path).remove_metadata().equals(SAMPLE_SCHEMA):
            raise ValueError(f"Invalid native Parquet sample types: {path}")
        frame = pd.read_parquet(path)
        if frame.empty:
            raise ValueError(f"Formal view is empty: {path}")
        audits = [json.loads(line) for line in path.with_name(path.stem + "_audit.jsonl").read_text(encoding="utf-8").splitlines()]
        check_no_leak(frame, headlines, audits)
        frames[name] = frame
        reports[name] = {"rows": len(frame), "all_news_filtered_rows": int(frame["mask"].map(sum).eq(0).sum()),
                         "cross_split_label_count": sum(a["label_crosses_split"] for a in audits),
                         "splits": {split: {"rows": len(g), "up": int(g.y.sum()),
                                            "down": int(len(g) - g.y.sum()), "up_ratio": float(g.y.mean())}
                                    for split, g in frame.groupby("split", sort=True)}}
        if set(reports[name]["splits"]) != {"train", "val", "test"}:
            raise ValueError(f"Formal view must have all three splits: {path}")
    formal = frames["samples.parquet"]
    for name in VIEWS[1:]:
        check_paired_cohort(formal, frames[name])
    formal_rows = formal.set_index("sid").to_dict("index")
    for row in formal.itertuples(index=False):
        active = [h for h, m in zip(row.hids, row.mask) if m]
        if not active or any(rel[h] < 5 for h in active):
            raise ValueError(f"Formal relevance threshold failed: {row.sid}")
        expected = sorted(active)
        expected.sort(key=lambda h: dates[h], reverse=True)
        expected.sort(key=lambda h: rel[h], reverse=True)
        if active != expected:
            raise ValueError(f"Formal title order failed: {row.sid}")
    for row in frames["samples_b3.parquet"].itertuples(index=False):
        active = [h for h, m in zip(row.hids, row.mask) if m]
        expected = sorted(active)
        expected.sort(key=lambda h: dates[h], reverse=True)
        if active != expected:
            raise ValueError(f"B3 title date order failed: {row.sid}")
    for row in frames["samples_b5.parquet"].itertuples(index=False):
        reference = formal_rows[row.sid]
        expected = [(h, int(d)) for h, d, m in zip(reference["hids"], reference["day_idx"], reference["mask"])
                    if m and confidence[h] >= 0.1]
        observed = [(h, int(d)) for h, d, m in zip(row.hids, row.day_idx, row.mask) if m]
        if observed != expected:
            raise ValueError(f"B5 must delete low-confidence titles from B2 top ten without refill: {row.sid}")
    # Independent check against exported raw-derived prices, for every formal row.
    prices = pd.read_parquet(out / "prices.parquet").set_index(["ticker", "date"])
    targets = pd.MultiIndex.from_arrays([formal.ticker, formal["T"]], names=["ticker", "date"])
    if not np.array_equal(prices.reindex(targets).y.to_numpy(), formal.y.to_numpy()):
        raise ValueError(f"{market} formal labels differ from prices")
    audit_path = out / "samples_audit.jsonl"
    audits = {a["sid"]: a for line in audit_path.read_text(encoding="utf-8").splitlines() if (a := json.loads(line))}
    keys = [(row.ticker, date) for row in formal.itertuples(index=False) for date in audits[row.sid]["price_dates"]]
    features = prices.reindex(pd.MultiIndex.from_tuples(keys, names=["ticker", "date"]))[["p_close", "p_high", "p_low"]]
    if not np.array_equal(features.to_numpy(np.float32).reshape(-1, 15), np.stack(formal.price_feat)):
        raise ValueError(f"{market} formal input prices differ from saved five-day provenance")
    return {"headline_rows": len(headlines), "paired_cohort_verified": True, "views": reports}


def finalize(root: Path, build: bool, package: bool) -> dict:
    missing = [p for market in MARKETS for p in input_paths(root, market) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Manual B-v2 transfer/extraction is still needed: " + ", ".join(str(p.relative_to(root)) for p in missing))
    manifest_path = root / "logs/a_formal_manifest.json"
    paths = [p for market in MARKETS for p in input_paths(root, market)]
    inputs_before = [file_record(root, p) for p in paths]
    code = [file_record(root, root / name) for name in CODE_FILES]
    if build:
        state_path = root / "logs/a_formal_build_state.json"
        existing = [root / "artifacts" / m / n for m in MARKETS for n in VIEWS if (root / "artifacts" / m / n).exists()]
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
        if existing and state is None:
            raise ValueError("Formal outputs already exist. Use verify/package; review changes before rebuilding a frozen cohort.")
        if state and (state["inputs"] != inputs_before or state["generation"]["code_files"] != code):
            raise ValueError("Inputs or generation code changed since the saved build; do not silently resume")
        # Validate both markets before writing either one.
        for market in MARKETS:
            headlines = pd.read_parquet(root / "artifacts" / market / "headlines.parquet")
            validate_headlines(headlines, market)
            validate_relevance(headlines, pd.read_parquet(root / "complexity" / f"{market}_relevance.parquet"))
            validate_p0(headlines, pd.read_parquet(root / "complexity" / f"{market}_p0.parquet"))
        state = state or {"inputs": inputs_before, "generation": {"git": git_snapshot(root), "code_files": code}, "completed": {}}
        write_json(state_path, state)
        for market in MARKETS:
            for stage in ("formal", "B3", "B5"):
                key = f"{market}/{stage}"
                name = "samples.parquet" if stage == "formal" else f"samples_{stage.lower()}.parquet"
                stage_paths = [root / "artifacts" / market / n for n in (name, Path(name).stem + "_audit.jsonl")]
                if key in state["completed"]:
                    if any(not p.exists() for p in stage_paths) or state["completed"][key] != [file_record(root, p) for p in stage_paths]:
                        raise ValueError(f"Completed output changed: {key}")
                    print(f"[{market}] Reusing verified completed stage {stage}", flush=True)
                    continue
                if any(p.exists() for p in stage_paths):
                    raise ValueError(f"Unrecorded partial output for {key}; preserve and review it before resuming")
                print(f"[{market}] Building {stage} from actual B inputs", flush=True)
                build_main(["--market", market, "--stage", stage, "--artifact-root", str(root / "artifacts"),
                            "--log-root", str(root / "logs"), "--relevance", str(root / "complexity" / f"{market}_relevance.parquet"),
                            "--p0", str(root / "complexity" / f"{market}_p0.parquet")])
                state["completed"][key] = [file_record(root, p) for p in stage_paths]
                write_json(state_path, state)
    reports = {}
    for market in MARKETS:
        print(f"[{market}] Verifying all three formal views", flush=True)
        reports[market] = verify_market(root, market)
    if inputs_before != [file_record(root, p) for p in paths]:
        raise ValueError("Input files changed during generation/verification; do not hand off")
    if code != [file_record(root, root / name) for name in CODE_FILES]:
        raise ValueError("Generation source changed during this operation")
    outputs = [root / "artifacts" / m / n for m in MARKETS for name in VIEWS
               for n in (name, Path(name).stem + "_audit.jsonl")]
    output_records = [file_record(root, p) for p in outputs]
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    if previous and (previous["inputs"] != inputs_before or previous["outputs"] != output_records):
        raise ValueError("Previously recorded formal inputs/outputs changed; investigate before replacing the manifest")
    generation = (state["generation"] if build else
                  previous.get("generation") if previous else None)
    manifest = {"stage": "formal", "verified_utc": datetime.now(timezone.utc).isoformat(),
                "expected_b_release": "b-complexity-v2", "generation": generation,
                "verification": {"git": git_snapshot(root), "code_files": code},
                "inputs": inputs_before, "outputs": output_records, "markets": reports,
                "protocol": {"B3": "recent ten by date; no P0 filter", "B5": "delete |P0_up-P0_down|<0.1 from B2 top ten; no refill",
                             "CN_complexity": "SE_P AUROC 0.587: full-cohort CAF is not an accepted confirmatory experiment; apply plan section 14",
                             "US_thinking": "Report B's v2 actual call/truncation statistics; do not replace them with nominal rho=5%."}}
    if generation is None:
        raise ValueError("No recorded generating code snapshot. Build with this script or recover the original provenance before packaging.")
    write_json(manifest_path, manifest)
    if package:
        packages = []
        (root / "deliverables").mkdir(parents=True, exist_ok=True)
        for market in MARKETS:
            destination = root / "deliverables" / f"A_formal_{market}.zip"
            files = [p for p in outputs if p.parts[-2] == market] + [manifest_path, root / "logs/data_stats.json"]
            with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for path in files:
                    archive.write(path, path.relative_to(root).as_posix())
            with zipfile.ZipFile(destination) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"ZIP CRC failed: {destination}")
            packages.append(file_record(root, destination))
        write_json(root / "deliverables/a_formal_packages.json", packages)
        manifest["packages"] = packages
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["status", "build", "verify", "package"], default="status")
    args = parser.parse_args(argv)
    if args.mode == "status":
        report = readiness(ROOT)
        write_json(ROOT / "logs/a_bc_readiness.json", report)
    else:
        report = finalize(ROOT, build=args.mode == "build", package=args.mode in {"build", "package"})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
