# 手动创建与上传 GitHub

用户已指定网络下载/上传由其手动操作。本轮没有创建远程仓库、邀请成员或推送代码。

1. 在 GitHub 创建私有空仓库 `agentpen-caf-a`。
2. 不选择初始化 README、许可证或 .gitignore，以免与交付包已有历史冲突。
3. 把交付项目解压到指定的最终本地目录，保留 `.git`（若使用源码 ZIP 而非完整项目包，按下述说明恢复 bundle）。
4. 在该目录中执行，替换真实仓库 URL：

```powershell
git remote add origin https://github.com/YOUR_ACCOUNT/agentpen-caf-a.git
git push -u origin main
git push -u origin a/data-backbone
```

main 只含空的初始化提交，实际实现位于 A 分支。首次推送 main 是初始化空仓库；之后所有代码通过 A 分支 PR 合并，按方案指定 B 审查 A，不能自动替其批准。

如果 origin 已存在，先用 `git remote -v` 查看，不直接覆盖。若 GitHub 已被初始化，先保留远程历史，通过正常克隆与复制文件提交，不使用强制推送。

若使用单独的 `agentpen-caf-a.bundle`：

```powershell
git clone agentpen-caf-a.bundle agentpen-caf-a
Set-Location agentpen-caf-a
git switch a/data-backbone
git remote rename origin local-bundle
git remote add origin https://github.com/YOUR_ACCOUNT/agentpen-caf-a.git
git push -u origin main
git push -u origin a/data-backbone
```

不要在网页逐个上传大型数据、GTE 缓存或模型权重；这些已在 `.gitignore` 排除。创建 PR 后，附上真实验证说明，明确数据与正式实验仍待哪些交付，避免把合成联调结果写成真实研究结果。
