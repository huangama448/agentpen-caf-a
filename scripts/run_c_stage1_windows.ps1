param([switch]$NoProxy, [switch]$ChecksOnly, [switch]$BenchmarkOnly, [switch]$CheckOnly, [int]$BatchSize=32)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'Project Python environment is missing.' }
& $taskPython -X utf8 (Join-Path $PSScriptRoot 'check_torch_windows.py') --phase cuda
if ($LASTEXITCODE -ne 0) { throw 'GPU preflight failed.' }
if ($CheckOnly) { return }
if ($BatchSize -le 0) { throw 'Batch size must be positive.' }
$taskVariables = @('PYTHONPATH','PYTHONIOENCODING','HF_HUB_DISABLE_TELEMETRY','HF_HUB_DISABLE_XET','HF_HUB_DISABLE_SYMLINKS_WARNING','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HOME','NO_PROXY','HF_HUB_DOWNLOAD_TIMEOUT')
$taskPrevious = @{}
foreach ($taskName in $taskVariables) { $taskPrevious[$taskName] = [Environment]::GetEnvironmentVariable($taskName, 'Process') }
$taskTranscript = $false
try {
    Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    $env:PYTHONIOENCODING = 'utf-8'
    $env:HF_HUB_DISABLE_TELEMETRY = '1'
    $env:HF_HUB_DISABLE_XET = '1'
    $env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
    $env:HF_HUB_OFFLINE = '0'
    $env:TRANSFORMERS_OFFLINE = '0'
    $env:HF_HOME = Join-Path $taskRoot 'artifacts\hf_cache'
    $env:HF_HUB_DOWNLOAD_TIMEOUT = '120'
    if ($NoProxy) { $env:NO_PROXY = '*' }
    New-Item -ItemType Directory -Path (Join-Path $taskRoot 'logs') -Force | Out-Null
    $taskLog = Join-Path $taskRoot ('logs\c_stage1_{0}.log' -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
    Start-Transcript -LiteralPath $taskLog | Out-Null
    $taskTranscript = $true
    Write-Host 'C-3/C-4: real input checks, synthetic fixtures, and full GTE encoding. No formal CAF training.'
    $taskOptions = @('--batch-size', [string]$BatchSize)
    if ($ChecksOnly) { $taskOptions += '--skip-encoding' }
    if ($BenchmarkOnly) { $taskOptions += '--benchmark-only' }
    & $taskPython -X utf8 -u (Join-Path $PSScriptRoot 'run_c_stage1.py') @taskOptions
    if ($LASTEXITCODE -ne 0) { throw ('C stage 1 stopped. See {0}. Completed files and checkpoints remain.' -f $taskLog) }
    Write-Host ('C stage 1 finished. Log: {0}' -f $taskLog)
} finally {
    if ($taskTranscript) { Stop-Transcript | Out-Null }
    foreach ($taskName in $taskVariables) { [Environment]::SetEnvironmentVariable($taskName, $taskPrevious[$taskName], 'Process') }
}
