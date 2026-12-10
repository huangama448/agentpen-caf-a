"""Package verified REAL prepare artifacts locally for user-managed transfers."""
from __future__ import annotations

import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.build_dataset import write_json
from scripts.audit_real_data_a import sha256


def main():
    stats = json.loads((ROOT / "logs/data_stats.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "logs/a_prepare_manifest.json").read_text(encoding="utf-8"))
    junit = ET.parse(ROOT / "logs/pytest_real.xml").getroot()
    suites = list(junit.iter("testsuite"))
    if not suites or any(int(s.get("failures", 0)) or int(s.get("errors", 0)) or int(s.get("skipped", 0)) for s in suites):
        raise ValueError("Require a complete passing real-data test run before packaging")
    for item in manifest["files"]:
        path = ROOT / item["path"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Artifact changed since audit: {path}; rerun audit first")
    for item in manifest["code_snapshot"]:
        if sha256(ROOT / item["path"]) != item["sha256"]:
            raise ValueError(f"Code changed since audit: {item['path']}; rerun audit first")
    summary = ["# 成员 A：真实数据准备交接（2026-12-10，company v2）", "",
               "本次交接使用标题接口 v1.1：hid、ticker、date、text、split、company。US company 来自原始 CSV name，CN company 为股票简称。原有五列、hid、行顺序、价格和样本未因新增公司名改变。", "",
               "临时样本未筛选相关新闻，不能作为正式实验样本或成绩。文件传输、接收确认和人工签认以实际记录为准；本脚本仅生成本地包。", "",
               "| 市场 | 股票数 | 原始标题行 | 清洗后标题 | 训练临时样本 | 验证临时样本 | 测试临时样本 | 合计 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for market in ("US", "CN"):
        s = stats[market]
        summary.append(f"| {market} | {s['headlines']['tickers']:,} | {s['headlines']['raw_rows']:,} | {s['headlines']['clean_rows']:,} | " +
                       " | ".join(f"{s['temporary']['splits'][part]['samples']:,}" for part in ("train", "val", "test")) +
                       f" | {s['temporary']['total']:,} |")
    summary += ["", "## 已核实的范围差异", "",
                "- US 按用户明确决定排除 C、DDpA、SPG、WFC，保留 106 只。不同证券价格没有强行配对；只对 Unp→UNP、snap→SNAP 做大小写对齐。",
                "- CN 300 组名称/代码通过全部可比日期的成交量精确匹配，要求唯一双射且至少 20 个正成交量日期；具名预处理价格只用于身份核验，模型特征全部从 raw 重算。",
                "- 新闻清洗条数按实际统计披露，与方案引用的各约 19 万条存在差异，来源版本/清洗口径的差异尚未完全解释；未为贴合原文而额外抽样。B 应用实际行数重做全量打分/前向成本预算，不擅自改变子集或降级路线。",
                "- 日期按目标日 T 划分；跨边界标签按方案保留并披露，T+1 不作输入。",
                "", "| 市场 | 训练上涨比例 | 验证上涨比例 | 测试上涨比例 | 跨划分标签数 |",
                "|---|---:|---:|---:|---:|"]
    for market in ("US", "CN"):
        s = stats[market]["temporary"]
        summary.append(f"| {market} | " + " | ".join(f"{s['splits'][part]['up_ratio']:.2%}" for part in ("train", "val", "test")) + f" | {s['cross_split_label_count']} |")
    summary += ["", "## 给 B 的文件与下一项交付", "",
                "读取 `artifacts/{US,CN}/headlines.parquet`，提示词中的公司名使用 company，股票标识使用 ticker，按 hid 缓存相关性、P0、隐藏状态。headline 的 split 按标题自身日期划分。交回 `complexity/{US,CN}_relevance.parquet` 和 `{US,CN}_p0.parquet`；正式复杂度接口不变。",
                "", "## 给 C 的文件与下一项交付", "",
                "用相同 headlines 计算真实 gte-large / gte-large-zh：输出 `artifacts/{US,CN}/emb/gte.npy` 和 `emb/hid_index.json`，须覆盖全部标题、1024 维。临时 samples 可用于框架开发，不用于主表；正式 cohort 等 B 的相关分到位后构造。",
                "", "## 校验和人工检查", "",
                "- 每市场样本都已检查日期、股票、标题 ID、五日价格输入与下一日标签。完整验证结果见 `logs/real_data_verification.json`。",
                "- 每市场随机 20 条标题已逐条对照原文件，见 `headline_source_check_20.csv`；仍须本人审阅并签认。",
                "- 每市场 3 股×5 日已独立从 raw 以 Decimal 重算，见 `price_independent_check_3x5.csv`；仍须本人手算/复核签认。",
                "- 全部交接文件 SHA256、大小、源数据提交与代码状态见 `logs/a_prepare_manifest.json`。处理代码有未提交修改，不能把 HEAD 误认为最终代码快照；清单另记录代码校验值。",
                "- B/C 开始计算后冻结本次 headlines 和 hid；改变范围、清洗或排序必须同步重建下游缓存。",
                "- 本次只新增 company，旧五列及样本文件逐项/逐字节不变的证据见 `logs/headline_company_upgrade.json`。标题文件哈希随新增列改变；C 的纯 text 编码仍按原 hid 对齐。",
                "- hids 和 mask 在 Parquet 中为真实 fixed_size_list，长度固定 10；不是 JSON 字符串。pandas 读入时单元格可能显示为 numpy 数组。当前只有 samples_tmp.parquet，正式 samples.parquet 等相关分后生成，使用相同长度 10 的保存规格。",
                "", "## 手动传输", "",
                "本地 `deliverables/A_prepare_US.zip`、`A_prepare_CN.zip` 已使用 company v2 标题重新打包，各含对应市场产物、统计、来源、接口文档与单市场校验清单；从项目根目录解压保留相对路径。代码按 Git 工作流程提交，数据包由用户手动传输。",
                "", "```powershell", "& 'D:\\app\\anaconda\\python.exe' -X utf8 scripts/check_a_inputs.py --phase prepare",
                "& 'D:\\app\\anaconda\\python.exe' -X utf8 -m pytest -q", "```", ""]
    (ROOT / "docs/real_data_handoff.md").write_text("\n".join(summary), encoding="utf-8")
    destination = ROOT / "deliverables"
    destination.mkdir(exist_ok=True)
    common = ["docs/interfaces.md", "docs/real_data_handoff.md", "configs/us_data_policy.json",
              "docs/cn_ticker_map.json", "logs/data_stats.json", "logs/data_download.json",
              "logs/cn_ticker_mapping_evidence.json", "logs/cn_news_archive.json", "logs/real_data_verification.json", "logs/a_prepare_manifest.json",
              "logs/pytest_real.txt", "logs/pytest_real.xml", "docs/CMIN_LICENSE.txt",
              "logs/headline_company_upgrade.json", "docs/B_交接字段核对_company_v2.md"]
    packages = []
    for market in ("US", "CN"):
        files = [ROOT / path for path in common] + sorted(p for p in (ROOT / f"artifacts/{market}").iterdir() if p.is_file())
        market_manifest = destination / f"A_prepare_{market}_manifest.json"
        write_json(market_manifest, {"market": market, "stage": "real_prepare_not_formal", "headline_schema_version": "1.1_company",
                                  "source": manifest["source"], "code_snapshot": manifest.get("code_snapshot", []),
                                  "files": [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]})
        package = destination / f"A_prepare_{market}.zip"
        with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in files + [market_manifest]:
                archive.write(path, path.relative_to(ROOT).as_posix())
        with zipfile.ZipFile(package) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"ZIP CRC failed: {package}")
        packages.append({"path": package.relative_to(ROOT).as_posix(), "bytes": package.stat().st_size, "sha256": sha256(package)})
    write_json(destination / "packages.json", packages)
    print(json.dumps(packages, indent=2))


if __name__ == "__main__":
    main()
