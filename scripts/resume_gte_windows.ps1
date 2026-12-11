param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'Project .venv is missing.' }
$taskPreviousPythonPath = $env:PYTHONPATH
$taskTranscript = $false
try {
    Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    & $taskPython -X utf8 (Join-Path $PSScriptRoot 'check_torch_windows.py') --phase cuda
    if ($LASTEXITCODE -ne 0) { throw 'CUDA preflight failed.' }
    if ($CheckOnly) { return }
    $taskLog = Join-Path $taskRoot ('logs\gte_terminal_{0}.log' -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
    Start-Transcript -LiteralPath $taskLog | Out-Null
    $taskTranscript = $true
    Write-Host 'Resuming US then CN from saved checkpoints using local weights. Keep this terminal open.'
    & $taskPython -X utf8 -u (Join-Path $PSScriptRoot 'run_gte_offline.py')
    if ($LASTEXITCODE -ne 0) { throw ('Encoding stopped. Checkpoints remain. Log: {0}' -f $taskLog) }
    Write-Host 'Both markets completed and validated. See logs/gte_full_job.json.'
} finally {
    if ($taskTranscript) { Stop-Transcript | Out-Null }
    if ($null -eq $taskPreviousPythonPath) { Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue }
    else { $env:PYTHONPATH = $taskPreviousPythonPath }
}
