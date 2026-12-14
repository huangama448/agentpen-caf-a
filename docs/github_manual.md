# 上传到已创建的 GitHub 仓库

目标仓库：<https://github.com/huangama448/agentpen-caf-a>。2026-12-10 网页检查显示它是公开空仓库，尚未上传任何文件。本会话终端连接 GitHub 失败，且项目 `.git/config` 被会话沙盒限制为只读，因此由用户在自己的终端执行脚本，不需要安装 ChatGPT GitHub 插件。

## 在当前项目目录执行

```powershell
Set-Location -LiteralPath 'D:\Desktop\Grade4\深度学习\在 AgentPEN 上引入语义复杂度的复杂度感知融合'
& .\scripts\publish_github.ps1 -DryRun
& .\scripts\publish_github.ps1
```

第一条脚本命令只检查文件清单，不修改暂存区、提交、远程地址或网络状态。第二条才提交和推送。如果执行策略阻止本地脚本，可仅对这一次 PowerShell 进程执行已检查的本项目脚本：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\publish_github.ps1
```

这不会修改系统或用户的永久执行策略。GitHub 如果要求登录，在本机的 Git Credential Manager 提示中完成，不要把密码或令牌粘贴到聊天中。

## 脚本具体做什么

1. 读取 `configs/github_publish_files.txt` 的明确清单，核对文件存在、路径、大小、当前分支和已有暂存内容。
2. 如果尚无 origin，添加本次目标 URL；已有 origin 或 push URL 指向别处时停止，不覆盖。
3. 读取远端分支；若 main 已有不同历史则停止，不强推覆盖。
4. 只暂存明确清单中的共享文件并提交到 `a/data-backbone`；不使用 `git add .`，不提交无关的已有暂存文件。
5. 远端为空时推送本地 main 的空初始化提交，再推送 `a/data-backbone`；不将实现直接合入 main。
6. 用远端 refs 与本地提交号核对，成功后将回执存入本地 `logs/github_publish.json` 并打印分支、提交和 PR 链接。失败时直接报错，不能把尝试推送当成上传完成。

实现分支入口：<https://github.com/huangama448/agentpen-caf-a/tree/a/data-backbone>。

## 最后创建审查 PR

打开脚本打印的比较页：

<https://github.com/huangama448/agentpen-caf-a/compare/main...a/data-backbone?expand=1>

点击 Create pull request，标题和正文使用 `docs/github_pr.md`。由 B 审查 A 后合并；脚本不会代替审查或合并。B 的 GitHub 用户名尚未提供，不自动邀请或指定虚构账号。

若本机已安装且登录 GitHub CLI，也可执行：

```powershell
gh pr create --repo huangama448/agentpen-caf-a --base main --head a/data-backbone --title '[A] 初始化全组框架并交付真实数据准备实现' --body-file docs/github_pr.md
```

## 上传范围

上传全组可复现源码、脚本、公共配置、显式股票范围政策和映射、完整作业版方案、三人任务书、接口、交接与验证摘要、AI 使用说明、A 的 LaTeX 和展示内容草稿，以及 PR 模板。A 运行的准备/检查脚本也属于共享源码。

仅保留在本地：`data/raw/`、`artifacts/`、`logs/`、`results/`、`deliverables/`、权重/向量、数据包、人工检查 CSV、逐样本 JSONL、原论文 PDF 和旧详细版。大型数据仍用原先数据包手动交给 B/C。

若要上传未来新增的源码，先将其加入明确清单；不要为省事改成 `git add .`。
