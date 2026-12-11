param([string]$Python)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
if (-not $Python) {
    $taskPythonCandidates = @(
        'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1208-852-0_26.1208.852.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
    )
    $Python = $taskPythonCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not $Python) { throw 'Pass -Python with a working Python 3.10-3.12 executable.' }
$taskOldPythonPath = $env:PYTHONPATH
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
try {
    $taskVenvPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $taskVenvPython)) {
        & $Python -m venv (Join-Path $taskRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
    }
    & $taskVenvPython -m pip --isolated --disable-pip-version-check install --only-binary=:all: --index-url https://pypi.org/simple -r requirements_C.txt
    if ($LASTEXITCODE -ne 0) { throw 'C dependencies could not be installed.' }
    & $taskVenvPython -m pip --isolated --disable-pip-version-check install --only-binary=:all: torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed.' }
    & $taskVenvPython -c 'import torch; print(torch.__version__); assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0)); print((torch.ones(2,device="cuda")+1).cpu())'
    if ($LASTEXITCODE -ne 0) { throw 'GPU execution check failed.' }
    Write-Host 'Environment ready. Return to C for validation and GTE execution.'
} finally {
    if ($null -eq $taskOldPythonPath) { Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue }
    else { $env:PYTHONPATH = $taskOldPythonPath }
}
