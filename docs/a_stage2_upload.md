# A 本轮手动上传与接收

以下命令由用户在项目根目录执行；本轮没有自动提交或上传。不要运行旧的初始化发布脚本覆盖现有远端历史。

## 先交付数据

推荐直接上传 `deliverables/A_stage2_handoff.zip` 及其整包校验文件 `deliverables/a_stage2_bundle.json`，总包包含下列全部文件和交接文档。B/C 先解压到独立接收目录，再按下文将两个正式数据 ZIP 解压到各自项目根目录；不要把源码 ZIP 自动覆盖开发目录。

将以下文件作为同一 GitHub Release 的附件上传，或直接发给 B/C：

- `deliverables/A_formal_US.zip`
- `deliverables/A_formal_CN.zip`
- `deliverables/A_stage2_source.zip`
- `deliverables/A_stage2_evidence.zip`
- `deliverables/A_tuning_evidence.zip`
- `deliverables/a_stage2_packages.json`
- `deliverables/A_slides.pdf`（展示草稿，不是实验结果）

前两个包是正式样本，后面是生成源码、验收证据和验证集诊断，不能把验证集成绩放入测试主表。A 的报告章节在 `report/a_sections.tex`，四页展示可编辑源文件为 `report/a_slides.tex`（Beamer），未生成 PPTX。

## 提交代码并补上实际提交号

本地环境对 `.git` 只读，因此最终提交须由用户完成。`45e397b` 只是生成时的基础 HEAD；实际执行代码的逐文件 SHA256 已随包保留，不把它当作最终生成提交。

在 PowerShell 中先检查当前分支和原有暂存内容，确保是 `a/data-backbone`，且没有其他工作需要保留在暂存区。随后：

```powershell
git status --short
git branch --show-current
git diff --cached --name-only
git add --pathspec-from-file=configs/github_publish_files.txt
git diff --cached --check
git diff --cached --stat
git commit -m "[A] Finalize paired samples, review CAF and record backbone checkpoint"
git rev-parse HEAD
git push -u origin a/data-backbone
```

若 push 提示远端更新，先处理远端历史，不强制推送。把 `git rev-parse HEAD` 的实际输出附在 B/C 交接消息中；不必重写数据 ZIP，避免改变已校验的哈希。

清单包含 C 本次接入的代码及 A 的局部修正，来源为 C `86c7552`，不是声称所有文件均由 A 原创。若 C 已继续修改，应在合并 PR 时按最新分支处理差异，不能直接把整个源码 ZIP 覆盖 C 的开发目录。

## B/C 验收

先按 `a_stage2_packages.json` 核对各文件 SHA256（接收目录用 path 的文件名部分定位），再将数据 ZIP 解压到已有同一版本 headlines/价格的项目根目录。数据 ZIP 内已有 `artifacts/{M}/...` 前缀：

```powershell
python -m zipfile -e A_formal_US.zip .
python -m zipfile -e A_formal_CN.zip .
foreach ($market in @('US', 'CN')) {
    foreach ($view in @('samples.parquet', 'samples_b3.parquet', 'samples_b5.parquet')) {
        python scripts/check_interface.py --market $market --phase headlines --sample-file $view
        if ($LASTEXITCODE -ne 0) { throw "Interface check failed: $market/$view" }
    }
}
```

用 C 的检查器分别检查两市场的 `samples.parquet`、`samples_b3.parquet`、`samples_b5.parquet`。同一市场三表 SID、日期、标签和价格完全一致。B3 不按相关分过滤；P0 只用于 B5 删除新闻，不补位、不删除目标样本。

`docs/a_stage2_handoff.md` 记录实际训练检查点与阻塞。B 可开始 B4/记忆检验；C 应先完成 C-7，CN 复杂度实验须先明确真实复杂度测试覆盖与探索性子集。
