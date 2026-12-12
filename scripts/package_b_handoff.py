"""把 B 的交接文件打成每个市场一个 ZIP，并写清单（行数、字节数、SHA256）。

包内按项目相对路径保存，接收方在项目根目录解压即可：python -m zipfile -e B_handoff_US.zip .
  complexity/{M}_relevance.parquet        → A（生成正式样本）
  complexity/{M}_p0.parquet               → A（B3 基线）
  artifacts/{M}/complexity.parquet        → C（CAF 主实验，ρ=5%）
  artifacts/{M}/complexity_rho0.parquet   → C（消融 A7 / 1 级降级）
  artifacts/{M}/llm/main/labels.parquet   → 报告（子集真实复杂度标签）
  results/probe_auroc_{M}.csv、results/probe_scatter_{M}.png、docs/se_quality_check_{M}.md、logs/cost/main/{M}_*.json
不含隐藏状态、原始采样输出和模型权重。

python scripts/package_b_handoff.py --out deliverables/b_handoff
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def files_for(m: str) -> list[Path]:
    fs = [ROOT / f"complexity/{m}_relevance.parquet", ROOT / f"complexity/{m}_p0.parquet",
          ROOT / f"artifacts/{m}/complexity.parquet", ROOT / f"artifacts/{m}/complexity_rho0.parquet",
          ROOT / f"artifacts/{m}/llm/main/labels.parquet",
          ROOT / f"results/probe_auroc_{m}.csv", ROOT / f"results/probe_scatter_{m}.png",
          ROOT / f"docs/se_quality_check_{m}.md"]
    fs += sorted((ROOT / "logs/cost/main").glob(f"{m}_*.json"))
    missing = [str(p.relative_to(ROOT)) for p in fs if not p.exists()]
    if missing:
        sys.exit(f"缺文件：{missing}")
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "deliverables/b_handoff")
    ap.add_argument("--code-commit", default="见 GitHub b/llm-complexity 分支")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), code_branch="b/llm-complexity",
                    code_commit=a.code_commit, packages=[])
    for m in ("US", "CN"):
        members = []
        for p in files_for(m):
            rec = dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha256(p))
            if p.suffix == ".parquet":
                rec["rows"] = pq.ParquetFile(p).metadata.num_rows
            members.append(rec)
        z = a.out / f"B_handoff_{m}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for r in members:
                zf.write(ROOT / r["path"], r["path"])
            zf.writestr(f"B_handoff_{m}_manifest.json", json.dumps(members, ensure_ascii=False, indent=2))
        manifest["packages"].append(dict(file=z.name, bytes=z.stat().st_size, sha256=sha256(z), market=m, members=members))
        print(f"✔ {z}  {z.stat().st_size / 1e6:.1f} MB")
        for r in members:
            print(f"   {r['path']:<45s} {r.get('rows', ''):>9} 行  {r['sha256'][:12]}")
    (a.out / "B_handoff_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单 → {a.out / 'B_handoff_manifest.json'}")


if __name__ == "__main__":
    main()
