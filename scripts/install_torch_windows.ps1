param([string]$Proxy, [switch]$NoProxy, [switch]$DownloadOnly, [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
if ($NoProxy -and $Proxy) { throw 'Choose either -NoProxy or -Proxy, not both.' }
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
$taskPython = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'Project .venv is missing. Run setup_c_windows.ps1 first.' }
& $taskPython (Join-Path $PSScriptRoot 'check_torch_windows.py') --phase python
if ($LASTEXITCODE -ne 0) { throw 'Python version does not match the wheel.' }

if (-not $NoProxy -and -not $Proxy) {
    $taskSettings = Get-ItemProperty -LiteralPath 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' -ErrorAction SilentlyContinue
    if ($taskSettings.ProxyEnable -eq 1 -and $taskSettings.ProxyServer -match '^[a-zA-Z0-9.\-]+:\d+$') {
        $Proxy = 'http://' + $taskSettings.ProxyServer
    }
}
$taskProxyArgs = @()
$taskPipProxyArgs = @()
if ($NoProxy) {
    $taskProxyArgs = @('--noproxy', '*')
    Write-Host 'Direct connection: proxy disabled for this operation only.'
} elseif ($Proxy) {
    $taskProxyArgs = @('--proxy', $Proxy)
    $taskPipProxyArgs = @('--proxy', $Proxy)
    Write-Host 'Using the configured proxy for this download only.'
}
if ($CheckOnly) { return }
$taskCurl = Join-Path $env:SystemRoot 'System32\curl.exe'
$taskDownloadDir = Join-Path $taskRoot 'artifacts\install_torch'
New-Item -ItemType Directory -Path $taskDownloadDir -Force | Out-Null
$taskIndexUrl = 'https://download.pytorch.org/whl/cu128/torch/'
$taskIndexPath = Join-Path $taskDownloadDir 'official_index.html'
& $taskCurl --fail --location --proto '=https' --proto-redir '=https' --connect-timeout 30 --max-time 120 @taskProxyArgs --output $taskIndexPath $taskIndexUrl
if ($LASTEXITCODE -ne 0) { throw 'Cannot read official PyTorch index. Check the connection/proxy.' }
$taskWheelName = 'torch-2.7.1+cu128-cp312-cp312-win_amd64.whl'
$taskPage = [IO.File]::ReadAllText($taskIndexPath)
$taskLinks = @([regex]::Matches($taskPage, 'href="([^"]+)"') | Where-Object {
    [Uri]::UnescapeDataString($_.Groups[1].Value).Split('#')[0].EndsWith('/' + $taskWheelName)
})
if ($taskLinks.Count -ne 1) { throw 'Expected exactly one matching wheel in the official index.' }
$taskUri = [Uri]::new([Uri]$taskIndexUrl, $taskLinks[0].Groups[1].Value)
if ($taskUri.Scheme -ne 'https' -or $taskUri.Host -notin @('download.pytorch.org', 'download-r2.pytorch.org')) {
    throw 'Unexpected wheel host. Refusing download.'
}
if ($taskUri.Fragment -notmatch '^#sha256=([a-fA-F0-9]{64})$') { throw 'Official wheel hash missing.' }
$taskExpectedHash = $Matches[1]
$taskWheelUrl = $taskUri.GetLeftPart([UriPartial]::Query)
$taskWheelPath = Join-Path $taskDownloadDir $taskWheelName
$taskPartialPath = $taskWheelPath + '.partial'
if (-not (Test-Path -LiteralPath $taskWheelPath)) {
    # Each curl exits and closes its file before the next resume attempt.
    # No pip temporary-file cleanup runs while the download is incomplete.
    $taskComplete = $false
    for ($taskAttempt = 1; $taskAttempt -le 30; $taskAttempt++) {
        Write-Host ('Downloading/resuming torch, attempt {0}/30. Ctrl+C keeps the partial file.' -f $taskAttempt)
        & $taskCurl --fail --location --proto '=https' --proto-redir '=https' --connect-timeout 30 --speed-limit 1024 --speed-time 120 @taskProxyArgs --continue-at - --output $taskPartialPath $taskWheelUrl
        $taskExitCode = $LASTEXITCODE
        if ($taskExitCode -eq 0) { $taskComplete = $true; break }
        if ($taskExitCode -notin @(5,6,7,18,28,35,52,55,56,92)) {
            throw ('Download stopped with curl code {0}; partial file retained. Do not install it.' -f $taskExitCode)
        }
        if ($taskAttempt -lt 30) { Start-Sleep -Seconds 3 }
    }
    if (-not $taskComplete) { throw 'Download incomplete; partial retained. Run this script again to resume.' }
    Write-Host 'Checking official SHA256...'
    if ((Get-FileHash -LiteralPath $taskPartialPath -Algorithm SHA256).Hash -ne $taskExpectedHash) {
        throw 'SHA256 mismatch. Partial retained for inspection; no installation performed.'
    }
    Move-Item -LiteralPath $taskPartialPath -Destination $taskWheelPath
}
if ((Get-FileHash -LiteralPath $taskWheelPath -Algorithm SHA256).Hash -ne $taskExpectedHash) {
    throw 'Existing wheel checksum mismatch. No installation performed.'
}
Write-Host 'Complete official wheel verified.'
if ($DownloadOnly) { return }
$taskOldNoProxy = $env:NO_PROXY
try {
    if ($NoProxy) { $env:NO_PROXY = '*' }
    & $taskPython -m pip --isolated --disable-pip-version-check install --only-binary=:all: --timeout 120 --resume-retries 0 @taskPipProxyArgs --index-url https://pypi.org/simple $taskWheelPath
    if ($LASTEXITCODE -ne 0) { throw 'Installation failed. The verified wheel is retained; retry does not download it again.' }
} finally {
    if ($null -eq $taskOldNoProxy) { Remove-Item Env:NO_PROXY -ErrorAction SilentlyContinue }
    else { $env:NO_PROXY = $taskOldNoProxy }
}
& $taskPython (Join-Path $PSScriptRoot 'check_torch_windows.py') --phase cuda
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installed but GPU execution check failed.' }
Write-Host 'PyTorch installed and GPU checked.'
