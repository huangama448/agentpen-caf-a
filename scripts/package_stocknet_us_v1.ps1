# Local packaging only: no downloads, uploads or Git writes.
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$root=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$utf8=[Text.UTF8Encoding]::new($false)
function Save-Text([string]$Path,[string]$Text){[IO.File]::WriteAllText((Join-Path $root $Path),$Text,$utf8)}
function Hash([string]$Path){return (Get-FileHash -LiteralPath (Join-Path $root $Path) -Algorithm SHA256).Hash.ToLowerInvariant()}
$dest=Join-Path $root 'artifacts_stocknet_v1\US'
if(-not(Test-Path -LiteralPath (Join-Path $dest 'native_file_audit.json'))){throw 'Native audit receipt required'}
$audit=Get-Content -LiteralPath (Join-Path $dest 'native_file_audit.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if($audit.status -ne 'PASS_NATIVE_FILE_AND_TRACE_CHECKS'){throw 'Audit did not pass'}
$decision=@'
## 2026-12-14：StockNet 风格 US 三表重建交付（最终输入已固定）

- 用户已要求按 B 的脚本继续，并重做必要部分；本条取代同日早先“输入未定”的阶段状态。B 代码不改，106 股，train/val/test = 15,568/1,577/2,268；三表共同 cohort，无额外剔除。完整口径、限制和待验收项见 docs/stocknet_us_v1_handoff.md。
- 新表位于 artifacts_stocknet_v1/US，不替换原全量 US/CN。T 为实际预测日，五自然日窗口内的有效预测交易步使用前一交易日价格；补零、time_mask、历史辅助目标及掩码配套交付。原 Lite 层及参数数量保留，旧输入数值兼容检查通过。
- 每步相关分≥8新闻覆盖在全局十条截断前检查；不新造排序规则。B3 不按 P0 筛选，B5 用 P0 只删不补，保留3条空新闻窗口。精确端点遵从 B 的 [-0.005,0.0055)。
- 原始价格收益和三份全部日期审计、SHA256核对通过。独立 Parquet 逐列重建被自动审批拦截（报告为 Visual Studio 遥测 HTTPS）；没有重试，提供 C 独立验收脚本，明确记为待验收。
- 规则固定前已知原全量及 B4 新样本测试成绩，故属于事后敏感性分析。B4 必须先核 SID；不跨 cohort 做配对检验。C 验收后重跑 US B2/CAF/B6/A6/A7 × 3种子，保留旧结果；CN 不重做测试实验。
- 辅助权重0.5、验证MCC选模、学习率1e-4冻结。接受现有 C-7 功能验收，不将其改写为 ACC≥53%门槛已通过；B/C签认仍待实际回复。本次没有神经网络重训完成声明。

'@
$dp=Join-Path $root 'docs\decisions.md'
$old=[IO.File]::ReadAllText($dp)
if(-not $old.Contains('StockNet 风格 US 三表重建交付（最终输入已固定）')){
    $i=$old.IndexOf("`n")+1
    Save-Text 'docs/decisions.md' ($old.Substring(0,$i)+"`n"+$decision+"`n"+$old.Substring($i))
}
$status=@'
## 本次更新（2026-12-14）：US StockNet 风格敏感性样本

按B脚本完成独立版本三张输入表，各19,413行（15,568/1,577/2,268），保留原全量结果；交付说明见 docs/stocknet_us_v1_handoff.md。时间掩码/辅助目标支持、六项规则边界检查、合成模型兼容检查、原始价格与全部日期审计及文件哈希核对已完成。独立Parquet逐列重建因自动审批拦截待C验收，C验收后需重训B2/CAF/B6/A6/A7。尚未将新训练、旧A基线或整项A任务写成全部完成。

'@
$sp=Join-Path $root 'docs\a_status.md';$old=[IO.File]::ReadAllText($sp)
if(-not $old.Contains('本次更新（2026-12-14）：US StockNet 风格敏感性样本')){
    $i=$old.IndexOf("`n")+1;Save-Text 'docs/a_status.md' ($old.Substring(0,$i)+"`n"+$status+"`n"+$old.Substring($i))
}
$source=@(
 '.gitignore','configs/base.yaml','configs/exp/b0.yaml','configs/exp/b1.yaml','configs/exp/b3.yaml','configs/exp/b5.yaml','configs/exp/caf_b3.yaml',
 'configs/stocknet_us_v1.json','data/__init__.py','data/build_dataset.py','data/contracts.py','data/c_dataset.py',
 'eval/__init__.py','eval/metrics.py','eval/train.py',
 'models/__init__.py','models/attention.py','models/backbone.py','models/baselines.py','models/caf.py','models/c_baselines.py','models/daily_auxiliary.py','models/temporal.py',
 'scripts/stocknet_rule.py','scripts/build_stocknet_cohort_a.py','scripts/build_stocknet_samples_a.py','scripts/test_stocknet_rule_a.py',
 'scripts/audit_c_stage23_offline.py','scripts/audit_stocknet_samples_a.py','scripts/check_stocknet_adapter_a.py','scripts/check_stocknet_files_a.ps1',
 'scripts/run_stocknet_experiments.py','scripts/upload_stocknet_us_v1.ps1','scripts/package_stocknet_us_v1.ps1',
 'docs/decisions.md','docs/a_status.md','docs/stocknet_rule_verification_20261214.md','docs/stocknet_us_v1_handoff.md'
)
$source+=@(Get-ChildItem -LiteralPath 'tests\fixtures\stocknet_legacy_models' -Filter '*.py' -File | ForEach-Object {'tests/fixtures/stocknet_legacy_models/'+$_.Name})
$source=@($source|Sort-Object -Unique)
foreach($p in $source){if(-not(Test-Path -LiteralPath $p -PathType Leaf)){throw "Missing source: $p"}}
$sourceHashes=[ordered]@{};$sourceLf=[ordered]@{}
foreach($p in $source){
    $sourceHashes[$p]=Hash $p
    $hasher=[Security.Cryptography.SHA256]::Create()
    try{$bytes=$utf8.GetBytes([IO.File]::ReadAllText((Join-Path $root $p)).Replace("`r`n","`n"));$sourceLf[$p]=([BitConverter]::ToString($hasher.ComputeHash($bytes))).Replace('-','').ToLowerInvariant()}finally{$hasher.Dispose()}
}
$sampleHashes=[ordered]@{}
foreach($p in @('samples.parquet','samples_b3.parquet','samples_b5.parquet')){$rel='artifacts_stocknet_v1/US/'+$p;$sampleHashes[$rel]=Hash $rel}
$sampleManifest=Get-Content -LiteralPath (Join-Path $dest 'samples_manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$assetHashes=[ordered]@{}
foreach($p in @('artifacts/US/headlines.parquet','artifacts/US/prices.parquet','artifacts/US/complexity.parquet','artifacts/US/complexity_rho0.parquet','artifacts/US/emb/hid_index.json','artifacts/US/emb/gte_meta.json')){$assetHashes[$p]=Hash $p}
$protocol=[ordered]@{id='US-stocknet-rel8-aligned-v1';source_base_commit='9337faa46edc052f586d0ff89c7a4a6c4cdd52ab';new_git_commit='PENDING_USER_MANUAL_COMMIT';c_stage3_source='2bd96d6837224d1574b5f57a9229903536273b18';research_status='post-hoc sensitivity';source_sha256=$sourceHashes;source_lf_sha256=$sourceLf;sample_sha256=$sampleHashes;asset_sha256=$assetHashes;counts=$sampleManifest.splits;c_jobs=15;independent_parquet_audit='PENDING_C_ACCEPTANCE';neural_training_completed=$false;original_acc_checkpoint_passed=$false}
Save-Text 'configs/stocknet_us_v1_protocol.json' ($protocol|ConvertTo-Json -Depth 20)
$publish=@($source+@('configs/stocknet_us_v1_protocol.json','configs/github_stocknet_publish_files.txt')|Sort-Object -Unique)
Save-Text 'configs/github_stocknet_publish_files.txt' ((@('# Source and documentation only. Comments are filtered before git add.')+$publish)-join "`n")
$release=@'
US StockNet-style sensitivity inputs rebuilt from B's unchanged rule.

Three paired tables: 19,413 each (train 15,568 / val 1,577 / test 2,268); 106 stocks; no new LLM calls. Includes calendar-aligned prior-trading-day prices, time masks and historical auxiliary targets. Original full-cohort artifacts/results are preserved.

Download A_stocknet_US_v1.zip and A_stocknet_code_v1.zip plus A_stocknet_SHA256SUMS.txt. Extract from project root after reviewing the code overlay. Reuse existing US headlines/prices/GTE and B v2 complexity/rho0 assets. New runner: scripts/run_stocknet_experiments.py; old C cached collate is incompatible.

Passed: generator assertions, six B-rule boundary checks, synthetic model parity/padding/auxiliary checks, native SHA256 and all date/raw-price trace checks. Independent Parquet column reconstruction remains PENDING C acceptance: local Python audit was blocked by automatic approval review reporting Visual Studio telemetry HTTPS. No new neural training was run.

C: verify inputs then rerun US B2/CAF/B6/A6/A7 x seeds 0/1/2. B: reconcile SID before reusing/rerunning B4. This is post-hoc sensitivity, not a preregistered confirmatory result. Keep both full-cohort and new results. New source commit is this Release's target commit; exact source and sample hashes are in configs/stocknet_us_v1_protocol.json. See docs/stocknet_us_v1_handoff.md.
'@
Save-Text 'deliverables/A_stocknet_release.md' $release
$b=@'
【A → B：US StockNet 风格样本已重建】
Release：https://github.com/huangama448/agentpen-caf-a/releases/tag/a-stocknet-us-v1
按你的 stocknet_rule.py 原样筛选，沿用106股，samples/samples_b3/samples_b5 各19,413行：train15,568、val1,577、test2,268；比例1:0.101298:0.145683，没有为凑2.1万调整规则或补证券。请先核对cohort.csv的SID；你的B4成绩若来自不同cohort，请按本次SID重算后交接，不直接沿用0.070。
已固定五自然日新闻、每步覆盖、前一交易日价格和变长时间掩码；B5空新闻3条保留。原全量数据/结果不变，不重跑大模型。原生价格/日期/哈希审计及合成兼容检查通过；独立Parquet逐列重建待C验收（本地该任务被自动审批拦截），没有伪报通过。
decisions.md 已记录为事后敏感性分析，请你和C确认口径；原ACC门槛仍记为未通过。新源码提交号以该Release target commit/上传回执为准，三表及源码SHA256见包内manifest和冻结配置。
'@
Save-Text 'deliverables/A_stocknet_to_B.txt' $b
$c=@'
【A → C：US StockNet 风格样本与配套代码交接】
Release：https://github.com/huangama448/agentpen-caf-a/releases/tag/a-stocknet-us-v1
下载A_stocknet_US_v1.zip、A_stocknet_code_v1.zip和SHA256清单，核对后在项目根目录解压。三表各19,413行：train15,568/val1,577/test2,268。原全量六表及结果保留；CN不重跑测试。
注意新T是实际预测日；价格只用各预测交易步的上一交易日。有效步2–5，必须传time_mask给GRU；辅助权重0.5，历史辅助目标排除最终预测日和补齐位。请使用包内加载器/训练器和scripts/run_stocknet_experiments.py，旧run_local_queue的缓存collate会漏掉新字段，不能直接使用。复用原GTE及B v2复杂度/rho0；模型层和参数量不变，旧输入的B1/B2/B6/CAF逐元素兼容检查通过。
生成器断言和三份全部日期/原始价格/哈希审计已通过。独立Parquet逐列重建仍待你验收：本地Python复核被自动审批拦截，未重启；脚本为scripts/audit_stocknet_samples_a.py，请先在你的环境完成验收。
验收后重跑US B2、CAF、B6、A6打乱、A7(v2 rho0) × 0/1/2种子，共15次。先用 --owner C --dry-run 检查计划，正式执行不带 --dry-run。LR1e-4、辅助0.5、验证MCC选模，其余冻结。共同SID内做显著性检验，并直接比较CAF与B6；两套cohort分开报告，不跨cohort配对。
这是已知旧测试结果后的敏感性分析，不写成事前确定。新提交号以Release target commit/上传回执为准，源码/三表SHA256见冻结清单。完整口径及Lite十条截断限制见docs/stocknet_us_v1_handoff.md，请确认。
'@
Save-Text 'deliverables/A_stocknet_to_C.txt' $c
Add-Type -AssemblyName System.IO.Compression.FileSystem
function Make-Zip([string]$Output,[string[]]$Files){
    $path=Join-Path $root $Output
    if(Test-Path -LiteralPath $path){throw "Refuse to replace package: $Output"}
    $zip=[IO.Compression.ZipFile]::Open($path,[IO.Compression.ZipArchiveMode]::Create)
    try{foreach($p in $Files){[IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip,(Join-Path $root $p),$p.Replace('\','/'),[IO.Compression.CompressionLevel]::Optimal)|Out-Null}}finally{$zip.Dispose()}
    $check=[IO.Compression.ZipFile]::OpenRead($path)
    try{if($check.Entries.Count -ne $Files.Count){throw 'ZIP entry count mismatch'}}finally{$check.Dispose()}
}
$dataFiles=@(Get-ChildItem -LiteralPath $dest -File | ForEach-Object {'artifacts_stocknet_v1/US/'+$_.Name})
Make-Zip -Output 'deliverables/A_stocknet_US_v1.zip' -Files $dataFiles
$receipts=@('logs/a_formal_manifest.json','logs/a_stocknet_adapter_checks.json','logs/a_stocknet_native_file_audit.json','logs/a_stocknet_samples_build.json')
$codeFiles=@($publish+$receipts|Sort-Object -Unique)
Make-Zip -Output 'deliverables/A_stocknet_code_v1.zip' -Files $codeFiles
$releaseAssets=@('A_stocknet_US_v1.zip','A_stocknet_code_v1.zip','A_stocknet_to_B.txt','A_stocknet_to_C.txt','A_stocknet_release.md')
$lines=@($releaseAssets|ForEach-Object {(Hash ('deliverables/'+$_))+'  '+$_})
Save-Text 'deliverables/A_stocknet_SHA256SUMS.txt' (($lines -join "`n")+"`n")
$copyTarget=Join-Path $env:TEMP 'agentpen_a_stage2'
New-Item -ItemType Directory -Path $copyTarget -Force|Out-Null
foreach($name in $releaseAssets+@('A_stocknet_SHA256SUMS.txt')){Copy-Item -LiteralPath (Join-Path 'deliverables' $name) -Destination (Join-Path $copyTarget $name)}
Write-Output 'Packages created; no Git mutation or remote transfer performed.'
Get-Item -LiteralPath 'deliverables\A_stocknet_US_v1.zip','deliverables\A_stocknet_code_v1.zip'|Format-Table Name,Length
Get-Content -LiteralPath 'deliverables\A_stocknet_SHA256SUMS.txt'
