"""Summarize actual A-9/A-10/A-13 evidence and prepare user-managed transfers."""
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    formal = read("logs/a_formal_manifest.json")
    packages = read("deliverables/a_formal_packages.json")
    for item in formal["outputs"] + packages:
        if digest(ROOT / item["path"]) != item["sha256"]:
            raise ValueError(f"Handoff changed since verification: {item['path']}")
    rows = ["# A 正式样本与代码审查交接", "", "本次使用 B v2 `99aca56` 与 C `86c7552`。下载、分片/整包/内部 SHA256、标题身份、GTE 与接口均已在本地核验。", "",
            "## 正式数据", "", "| 市场 | 训练 | 验证 | 测试 | 合计 |", "|---|---:|---:|---:|---:|"]
    for market in ("US", "CN"):
        view = formal["markets"][market]["views"]["samples.parquet"]
        rows.append(f"| {market} | " + " | ".join(f"{view['splits'][s]['rows']:,}" for s in ("train", "val", "test")) + f" | {view['rows']:,} |")
    rows += ["", "每个市场的 samples/samples_b3/samples_b5 共用 SID、标签、时间与价格，新闻视图不同。B3 按日期取最近十条，不用 P0 过滤；B5 在正式前十条内用 P0 删除低置信度标题、不补位。", "",
             "| 市场 | B5 全部标题被删但保留的样本 | 跨划分下一日标签 |", "|---|---:|---:|"]
    for market in ("US", "CN"):
        view = formal["markets"][market]["views"]["samples_b5.parquet"]
        rows.append(f"| {market} | {view['all_news_filtered_rows']} | {view['cross_split_label_count']} |")
    rows += ["", "## 可手动上传的样本包", "", "| 文件 | 字节数 | SHA256 |", "|---|---:|---|"]
    for item in packages:
        rows.append(f"| {item['path']} | {item['bytes']} | `{item['sha256']}` |")
    generation = formal["generation"]
    rows += ["", "包内包含三份样本、日期审计、统计与完整哈希清单；不含 GTE 或原始新闻。接收方保留已有的同版 headlines/价格，解压到项目根目录后，用 C 的 check_interface.py 检查三份视图。", "",
             "## 生成代码", "",
             f"运行时基础 HEAD：`{generation['git']['head']}`；dirty={generation['git']['dirty']}。这不是宣称全部生成代码已提交。生成时实际源码 SHA256：", "",
             "| 文件 | SHA256 |", "|---|---|"]
    for item in generation["code_files"]:
        rows.append(f"| {item['path']} | `{item['sha256']}` |")
    rows += ["", "原始 B 表与本机 Arrow 19.0.0 存在统计元数据兼容问题。兼容副本与原表所有列、值、dtype 精确一致；原件保留。完整转换链见 logs/b_parquet_compatibility.json。最终提交号由用户手动提交/上传后补充，不冒用基础 HEAD。", "", "## 骨干检查点", ""]
    selected = ROOT / "configs/a_selected_lr.json"
    if selected.exists():
        s = read("configs/a_selected_lr_initial.json" if (ROOT / "configs/a_selected_lr_initial.json").exists() else "configs/a_selected_lr.json")
        rows += [f"初始无辅助任务搜索：US、seed=0、按验证 MCC 选择 LR={s['learning_rate']}，测试集未用于选择。检查点通过：{s.get('checkpoint2', {}).get('passed', False)}。", "",
                 "| LR | 验证 ACC | 验证 MCC | 预测上涨比例 |", "|---|---:|---:|---:|"]
        for item in s["candidates"]:
            v = item["validation"]
            rows.append(f"| {item['learning_rate']} | {v['acc']:.4%} | {v['mcc']:.6f} | {v['predicted_up_ratio']:.4%} |")
        if not s.get("checkpoint2", {}).get("passed"):
            rows.append("\n初始搜索没有通过骨干验收，不能宣称主实验完成；不根据测试集调参，方案第14节辅助任务结果另附。")
    else:
        rows.append("两学习率搜索进行中，尚无通过检查点的声明。")
    auxiliary = ROOT / "configs/a_auxiliary_lr.json"
    if auxiliary.exists():
        a = read("configs/a_auxiliary_lr.json")
        rows += ["", "### 第14节固定权重0.5的辅助任务", "",
                 "辅助目标只来自输入窗口内已发生的每日涨跌，不使用目标日之后的信息。", "",
                 "| LR | 验证 ACC | 验证 MCC | 预测上涨比例 |", "|---|---:|---:|---:|"]
        for item in a["candidates"]:
            v = item["validation"]
            rows.append(f"| {item['learning_rate']} | {v['acc']:.4%} | {v['mcc']:.6f} | {v['predicted_up_ratio']:.4%} |")
        rows += ["", f"按验证MCC选择 LR={a['learning_rate']}；检查点通过：{a['checkpoint2']['passed']}。测试集未用于选择。"]
        if not a["checkpoint2"]["passed"]:
            rows.append("规定的两学习率与辅助任务均已执行，仍未通过骨干检查点；基础配置保持暂定，不启动A-11/A-12/A-14批量主实验。完整权重、验证预测、注意力与逐轮日志在 A_tuning_evidence.zip，供A/C共同排查。")
        diagnostic = a["price_only_diagnostic"]["validation"]
        rows += ["", f"仅价格诊断（验证专用，非正式B1）：ACC={diagnostic['acc']:.4%}，MCC={diagnostic['mcc']:.6f}，预测上涨比例={diagnostic['predicted_up_ratio']:.4%}。"]
    rows += ["", "## C 审查及接下来", "",
             "核心审查见 docs/review_C_by_A.md。真实128个US验证输入上，全关与骨干逐元素一致，全开logits最大差0.0001397431；CAF新增681参数。已补强目标日期范围校验与源码溯源。B/C后续接口规定读法门控只读四维c，called/source不入模，原方案差异在报告披露。", "",
             "- B：可接收正式样本，继续 B4 和记忆检验。",
             "- C：可接收正式样本；先处理骨干检查点和 C-7 随机复杂度真实训练对照，再进入主实验。",
             "- CN：SE_P AUROC=0.587；真实复杂度2300条只有训练2000/验证300，测试为零。需落实符合第14节的真实复杂度探索性子集与同cohort对照，不能仅按采样股票过滤或修改source冒充真实测试标签。",
             "- US：使用v2统计，按需思考成功25280条（约3.77%），截断约24.2%；不把名义预算5%当作成功调用比例。",
             "- 生成数据不依赖预测效果，未读取测试预测选参数；当前正式样本可先交付。",
             "- 展示：本地四页PDF为 deliverables/A_slides.pdf，可编辑源为 report/a_slides.tex（Beamer），未生成PPTX。",
             "- 手动上传、实际提交号补充及接收命令见 docs/a_stage2_upload.md。", ""]
    (ROOT / "docs/a_stage2_handoff.md").write_text("\n".join(rows), encoding="utf-8")
    evidence_names = ["logs/a_formal_manifest.json", "logs/bc_import_manifest.json", "logs/b_parquet_compatibility.json",
                      "logs/c_embedding_receipt.json", "logs/b_complexity_receipt.json", "logs/true_complexity_coverage.json",
                      "logs/a_caf_review_measurements.json", "logs/c_source_integration.json", "logs/a_formal_c_interface.json",
                      "logs/a_initial_tuning_diagnosis.json", "logs/a_tuning_verification.json", "results/a_auxiliary_progress.json",
                      "logs/data_stats.json", "docs/a_stage2_handoff.md", "docs/review_C_by_A.md",
                      "deliverables/incoming/B_v2/B_handoff_manifest.json", "deliverables/incoming/B_v2/B_release_parts.json",
                      "deliverables/incoming/C_stage1/C_delivery_manifest.json", "deliverables/incoming/C_stage1/C_release_assets.json"]
    evidence_names += [p.relative_to(ROOT).as_posix() for p in (ROOT / "configs").glob("a_*lr*.json")]
    evidence_names += [p.relative_to(ROOT).as_posix() for p in (ROOT / "logs").glob("pytest_a_*.xml")]
    evidence = ROOT / "deliverables/A_stage2_evidence.zip"
    with zipfile.ZipFile(evidence, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(set(evidence_names)):
            p = ROOT / name
            if p.is_file():
                z.write(p, name)
    tracked = subprocess.check_output(["git", "-C", str(ROOT), "-c", "core.quotepath=false", "ls-files"], text=True, encoding="utf-8").splitlines()
    # git quotePath can escape Chinese names; the explicit publish list provides them.
    publish = [s.strip() for s in (ROOT / "configs/github_publish_files.txt").read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]
    integrated = [item["path"] for item in read("logs/c_source_integration.json")]
    extra = ["scripts/package_a_stage2.py", "scripts/run_auxiliary_a.py", "models/daily_auxiliary.py", "tests/test_daily_auxiliary.py",
             "tests/test_c_review_a.py", "docs/a_stage2_handoff.md", "report/a_slides.tex"]
    source = ROOT / "deliverables/A_stage2_source.zip"
    source_files = []
    with zipfile.ZipFile(source, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(set(tracked + publish + integrated + extra)):
            p = ROOT / name
            if p.is_file() and p.suffix not in {".zip", ".parquet", ".npy", ".pdf"}:
                z.write(p, name)
                source_files.append({"path": name, "bytes": p.stat().st_size, "sha256": digest(p)})
        z.writestr("A_source_snapshot.json", json.dumps({"status": "uncommitted_working_tree_snapshot",
                   "base_head": generation["git"]["head"], "files": source_files}, ensure_ascii=False, indent=2))
    tuning = ROOT / "deliverables/A_tuning_evidence.zip"
    with zipfile.ZipFile(tuning, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in (ROOT / 'results').iterdir():
            if folder.is_dir() and any(token in folder.name for token in ('A_tune_', 'A_aux_tune_', 'A_diagnostic_')) and (folder / 'metrics.json').exists():
                for p in folder.rglob('*'):
                    if p.is_file():
                        z.write(p, p.relative_to(ROOT).as_posix())
    result = packages + [{"path":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size,"sha256":digest(p)} for p in (evidence,source,tuning,ROOT / 'deliverables/A_slides.pdf')]
    (ROOT / "deliverables/a_stage2_packages.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    bundle = ROOT / "deliverables/A_stage2_handoff.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_STORED) as z:
        for item in result:
            z.write(ROOT / item['path'], Path(item['path']).name)
        z.write(ROOT / "deliverables/a_stage2_packages.json", "a_stage2_packages.json")
        for name in ("a_stage2_handoff.md", "a_stage2_upload.md", "review_C_by_A.md"):
            z.write(ROOT / 'docs' / name, name)
    bundle_record = {"path": bundle.relative_to(ROOT).as_posix(), "bytes": bundle.stat().st_size, "sha256": digest(bundle)}
    (ROOT / "deliverables/a_stage2_bundle.json").write_text(json.dumps(bundle_record, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    print(json.dumps(bundle_record, indent=2))


if __name__ == "__main__":
    main()
