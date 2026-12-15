# AI-assisted: verified, ordinary push and Release upload; no force-push.
param([string]$DeliveryDirectory='', [switch]$UseClash, [switch]$ValidateOnly)
$ErrorActionPreference='Stop'
$repo='huangama448/agentpen-caf-a'
$remote='https://github.com/'+$repo+'.git'
$root=(Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if(-not $DeliveryDirectory){$DeliveryDirectory=Split-Path -Parent $root}
$delivery=(Resolve-Path -LiteralPath $DeliveryDirectory).Path
$manifestPath=Join-Path $delivery 'A_report_sections_v1_manifest.json'
$manifest=Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8|ConvertFrom-Json

function Invoke-Checked([string]$Program,[string[]]$ArgumentList){
    $prior=$ErrorActionPreference
    try {
        $ErrorActionPreference='Continue'
        & $Program @ArgumentList
        $code=$LASTEXITCODE
    } finally {$ErrorActionPreference=$prior}
    if($code -ne 0){throw "$Program failed, exit $code. Stop; do not force-push."}
}
function Get-CheckedText([string]$Program,[string[]]$ArgumentList){
    $prior=$ErrorActionPreference
    try {
        $ErrorActionPreference='Continue'
        $lines=& $Program @ArgumentList 2>&1
        $code=$LASTEXITCODE
    } finally {$ErrorActionPreference=$prior}
    if($code -ne 0){throw "$Program failed, exit $code. $($lines -join [Environment]::NewLine)"}
    return ($lines -join [Environment]::NewLine)
}

$oldHttp=$env:HTTP_PROXY
$oldHttps=$env:HTTPS_PROXY
Push-Location -LiteralPath $root
try {
    if($UseClash){$env:HTTP_PROXY='http://127.0.0.1:7897';$env:HTTPS_PROXY=$env:HTTP_PROXY}
    $head=Get-CheckedText 'git' @('rev-parse','HEAD')
    $branch=Get-CheckedText 'git' @('branch','--show-current')
    if($head.Trim() -ne $manifest.report_commit){throw 'HEAD differs from the packaged report commit. Repackage first.'}
    if($branch.Trim() -ne 'a/probe-ext'){throw 'Expected branch a/probe-ext.'}
    $status=Get-CheckedText 'git' @('status','--porcelain','--untracked-files=no')
    if($status.Trim()){throw 'Tracked changes remain. Inspect and commit or restore them before upload.'}
    $archive=Join-Path $delivery $manifest.archive
    if((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $manifest.archive_sha256){
        throw 'Archive SHA256 mismatch.'
    }
    if($ValidateOnly){Write-Output 'READY - report commit, branch, tracked files and archive SHA256 verified.';return}
    $notes=Join-Path $delivery 'A_report_release_notes.md'
    Invoke-Checked 'gh' @('auth','status','--hostname','github.com')
    Invoke-Checked 'git' @('push',$remote,'HEAD:refs/heads/a/probe-ext')
    # Listing succeeds with an empty list. Avoid treating an expected missing Release as a fatal stderr error.
    $releases=Get-CheckedText 'gh' @('release','list','--repo',$repo,'--limit','500','--json','tagName')
    $existing=@($releases|ConvertFrom-Json|Where-Object {$_.tagName -eq $manifest.release_tag})
    if($existing.Count -eq 0){
        Invoke-Checked 'gh' @('release','create',$manifest.release_tag,'--repo',$repo,
            '--target',$manifest.report_commit,'--title','A report sections v1',
            '--notes-file',$notes)
    } else {
        $tagRows=Get-CheckedText 'git' @('ls-remote','--tags',$remote,
            ('refs/tags/'+$manifest.release_tag),('refs/tags/'+$manifest.release_tag+'^{}'))
        $commits=@(($tagRows -split '[\r\n]+')|Where-Object {$_}|ForEach-Object {($_ -split '\s+')[0]})
        if($commits -notcontains $manifest.report_commit){throw 'Existing Release tag points elsewhere. Stop; do not move the tag.'}
    }
    Invoke-Checked 'gh' @('release','upload',$manifest.release_tag,'--repo',$repo,'--clobber',
        $archive,($archive+'.sha256'),$manifestPath,(Join-Path $delivery 'A_report_preview.pdf'))
    Invoke-Checked 'gh' @('release','view',$manifest.release_tag,'--repo',$repo,'--json','url,tagName,assets')
    Write-Output 'Uploaded report branch and Release. Forward A_report_message_to_B.txt after success.'
} finally {
    Pop-Location
    $env:HTTP_PROXY=$oldHttp
    $env:HTTPS_PROXY=$oldHttps
}
