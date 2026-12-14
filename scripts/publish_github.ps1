[CmdletBinding()]
param(
    [string]$RepositoryUrl = 'https://github.com/huangama448/agentpen-caf-a.git',
    [string]$Branch = 'a/data-backbone',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$ProjectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$ManifestPath = Join-Path $ProjectRoot 'configs/github_publish_files.txt'

function Invoke-ProjectGit {
    param([string[]]$Arguments)
    & git -C $ProjectRoot @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Git command failed (exit $LASTEXITCODE): git $($Arguments -join ' ')"
    }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'Git was not found. Install Git for Windows, then run this script in a new terminal.'
}
if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
    throw "Missing upload allowlist: $ManifestPath"
}
$Files = @(Get-Content -LiteralPath $ManifestPath -Encoding UTF8 |
    ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith('#') })
if ($Files.Count -eq 0 -or @($Files | Select-Object -Unique).Count -ne $Files.Count) {
    throw 'Upload allowlist is empty or contains duplicate paths.'
}
$RootPrefix = $ProjectRoot.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
foreach ($RelativePath in $Files) {
    if ([IO.Path]::IsPathRooted($RelativePath) -or $RelativePath -match '(^|/)\.\.(/|$)' -or
        $RelativePath -match '^(\.git/|data/raw/|artifacts/|logs/|results/|deliverables/|\.env($|\.))' -or
        $RelativePath -match '\.(parquet|npy|npz|pt|pth|safetensors|zip|bundle|pdf)$') {
        throw "Disallowed upload path: $RelativePath"
    }
    $AbsolutePath = [IO.Path]::GetFullPath((Join-Path $ProjectRoot $RelativePath))
    if (-not $AbsolutePath.StartsWith($RootPrefix, [StringComparison]::OrdinalIgnoreCase) -or
        -not (Test-Path -LiteralPath $AbsolutePath -PathType Leaf)) {
        throw "Missing file or path outside project: $RelativePath"
    }
    if ((Get-Item -LiteralPath $AbsolutePath).Length -gt 10MB) {
        throw "Unexpected large source file: $RelativePath"
    }
}
$CurrentBranch = (Invoke-ProjectGit -Arguments @('branch', '--show-current')).Trim()
if ($CurrentBranch -ne $Branch) {
    throw "Current branch is '$CurrentBranch'. Switch to '$Branch' before publishing; no branch was changed."
}
$AlreadyStaged = @(Invoke-ProjectGit -Arguments @('-c', 'core.quotepath=false', 'diff', '--cached', '--name-only', '--no-renames'))
$UnexpectedStaged = @($AlreadyStaged | Where-Object { $_ -notin $Files })
if ($UnexpectedStaged.Count -gt 0) {
    throw "Index already contains files outside the allowlist. Resolve these first: $($UnexpectedStaged -join ', ')"
}
Write-Host "Project: $ProjectRoot"
Write-Host "Repository: $RepositoryUrl"
Write-Host "Branch: $Branch"
Write-Host "Allowlisted shared files: $($Files.Count)"
if ($DryRun) {
    $Files | ForEach-Object { Write-Host "  $_" }
    Write-Host 'DRY RUN PASSED. No index, commit, remote or network changes were made.'
    return
}

$Remotes = @(Invoke-ProjectGit -Arguments @('remote'))
if ('origin' -notin $Remotes) {
    Invoke-ProjectGit -Arguments @('remote', 'add', 'origin', $RepositoryUrl)
} else {
    $ExistingUrl = (Invoke-ProjectGit -Arguments @('remote', 'get-url', 'origin')).Trim().TrimEnd('/')
    if ($ExistingUrl -ne $RepositoryUrl.TrimEnd('/')) {
        throw "Existing origin differs from the requested repository: $ExistingUrl. It was not overwritten."
    }
    $PushUrl = (Invoke-ProjectGit -Arguments @('remote', 'get-url', '--push', 'origin')).Trim().TrimEnd('/')
    if ($PushUrl -ne $RepositoryUrl.TrimEnd('/')) {
        throw 'origin has a different push URL. Inspect git remote -v before proceeding.'
    }
}

# Check remote history BEFORE staging or committing. Never force-push.
$RemoteHeads = @(Invoke-ProjectGit -Arguments @('ls-remote', '--heads', 'origin'))
$MainLine = @($RemoteHeads | Where-Object { $_ -match '\srefs/heads/main$' })
$LocalMain = (Invoke-ProjectGit -Arguments @('rev-parse', 'main')).Trim()
if ($MainLine.Count -gt 0 -and ($MainLine[0] -split '\s+')[0] -ne $LocalMain) {
    throw 'Remote main has different history. Stop and integrate that history; this script will not replace it.'
}
if ($MainLine.Count -eq 0) {
    $MainFiles = @(Invoke-ProjectGit -Arguments @('ls-tree', '-r', '--name-only', 'main'))
    if ($MainFiles.Count -gt 0) {
        throw 'Local main contains implementation files. Only an empty initialization commit may bootstrap remote main.'
    }
}
Invoke-ProjectGit -Arguments (@('add', '--') + $Files)
$Staged = @(Invoke-ProjectGit -Arguments @('-c', 'core.quotepath=false', 'diff', '--cached', '--name-only', '--no-renames'))
if (@($Staged | Where-Object { $_ -notin $Files }).Count -gt 0) {
    throw 'Unexpected staged file detected; commit and push stopped.'
}
Invoke-ProjectGit -Arguments @('diff', '--cached', '--check')
if ($Staged.Count -gt 0) {
    Invoke-ProjectGit -Arguments @('commit', '-m', '[A] Publish shared framework, course tasks and real-data preparation')
} else {
    Write-Host 'No new source changes to commit; publishing the existing branch.'
}

# Audit the entire branch tree as well as this commit's staging area.
$Tracked = @(Invoke-ProjectGit -Arguments @('-c', 'core.quotepath=false', 'ls-tree', '-r', '--name-only', 'HEAD'))
$OutsideAllowlist = @($Tracked | Where-Object { $_ -notin $Files })
if ($OutsideAllowlist.Count -gt 0) {
    throw "Branch contains unlisted tracked files. Nothing was pushed: $($OutsideAllowlist -join ', ')"
}
if ($MainLine.Count -eq 0) {
    Invoke-ProjectGit -Arguments @('push', '-u', 'origin', 'main')
}
Invoke-ProjectGit -Arguments @('push', '-u', 'origin', $Branch)

$Expected = (Invoke-ProjectGit -Arguments @('rev-parse', 'HEAD')).Trim()
$VerifiedHeads = @(Invoke-ProjectGit -Arguments @('ls-remote', '--heads', 'origin', 'main', $Branch))
$VerifiedBranch = @($VerifiedHeads | Where-Object { $_ -match ('\srefs/heads/' + [regex]::Escape($Branch) + '$') })
$VerifiedMain = @($VerifiedHeads | Where-Object { $_ -match '\srefs/heads/main$' })
if ($VerifiedBranch.Count -ne 1 -or ($VerifiedBranch[0] -split '\s+')[0] -ne $Expected -or
    $VerifiedMain.Count -ne 1 -or ($VerifiedMain[0] -split '\s+')[0] -ne $LocalMain) {
    throw 'Push returned but remote refs do not match local refs. Inspect the repository; do not assume completion.'
}
$ReceiptDirectory = Join-Path $ProjectRoot 'logs'
New-Item -ItemType Directory -Path $ReceiptDirectory -Force | Out-Null
@{
    repository = $RepositoryUrl
    branch = $Branch
    commit = $Expected
    main_commit = $LocalMain
    shared_files = $Files.Count
    manifest_sha256 = (Get-FileHash -LiteralPath $ManifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
    remote_refs_verified = $true
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $ReceiptDirectory 'github_publish.json') -Encoding UTF8
$WebUrl = $RepositoryUrl -replace '\.git$', ''
Write-Host "UPLOAD VERIFIED: $WebUrl/tree/$Branch"
Write-Host "Commit: $Expected"
Write-Host "Create the review PR (do not merge it yourself): $WebUrl/compare/main...${Branch}?expand=1"
Write-Host 'PR title/body are ready in docs/github_pr.md. B reviews A; reviewer identity must be confirmed by the team.'
