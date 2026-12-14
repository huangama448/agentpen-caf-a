param([switch]$UseClash,[switch]$DryRun)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$root=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
if($UseClash){
    $env:HTTP_PROXY='http://127.0.0.1:7897';$env:HTTPS_PROXY=$env:HTTP_PROXY;$env:ALL_PROXY=$env:HTTP_PROXY
    $env:GODEBUG='http2client=0'
}
function Invoke-GitChecked([string[]]$GitArgs){
    & git -c http.version=HTTP/1.1 @GitArgs
    if($LASTEXITCODE -ne 0){throw "Git failed: $($GitArgs -join ' '). Stop; do not force-push."}
}
$repo='huangama448/agentpen-caf-a';$tag='a-stocknet-us-v1'
$files=@('A_stocknet_US_v1.zip','A_stocknet_code_v1.zip','A_stocknet_SHA256SUMS.txt','A_stocknet_to_B.txt','A_stocknet_to_C.txt','A_stocknet_release.md')
foreach($name in $files){if(-not(Test-Path -LiteralPath (Join-Path 'deliverables' $name))){throw "Missing: $name"}}
foreach($line in Get-Content -LiteralPath 'deliverables\A_stocknet_SHA256SUMS.txt'){
    if($line -notmatch '^([0-9a-f]{64})  (.+)$'){throw 'Malformed SHA256 file'}
    $expected=$Matches[1];$name=$Matches[2]
    if((Get-FileHash -LiteralPath (Join-Path 'deliverables' $name) -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected){throw "SHA256 mismatch: $name"}
}
$allow=@(Get-Content -LiteralPath 'configs\github_stocknet_publish_files.txt' -Encoding UTF8 | ForEach-Object {$_.Trim()} | Where-Object {$_ -and -not $_.StartsWith('#')})
if(-not $allow.Count){throw 'Empty source allowlist'}
foreach($name in $allow){if(-not(Test-Path -LiteralPath $name -PathType Leaf)){throw "Missing source: $name"}}
$protocol=Get-Content -LiteralPath 'configs\stocknet_us_v1_protocol.json' -Raw -Encoding UTF8 | ConvertFrom-Json
$expectedPublish=@($protocol.source_sha256.PSObject.Properties.Name)+@('configs/stocknet_us_v1_protocol.json','configs/github_stocknet_publish_files.txt')
if(@(Compare-Object ($allow|Sort-Object -Unique) ($expectedPublish|Sort-Object -Unique)).Count){throw 'Source allowlist differs from frozen protocol'}
foreach($entry in $protocol.source_sha256.PSObject.Properties){
    $path=Join-Path $root $entry.Name
    if((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Value){
        $text=[IO.File]::ReadAllText($path).Replace("`r`n","`n")
        $hasher=[Security.Cryptography.SHA256]::Create()
        try{$normalized=([BitConverter]::ToString($hasher.ComputeHash([Text.Encoding]::UTF8.GetBytes($text)))).Replace('-','').ToLowerInvariant()}finally{$hasher.Dispose()}
        if($normalized -ne $protocol.source_lf_sha256.($entry.Name)){throw "Frozen source changed: $($entry.Name)"}
    }
}
if($DryRun){Write-Output "DRY RUN OK: assets, SHA256 and $($allow.Count) allowlisted source files checked; no Git mutation or network request.";return}
$staged=@(& git diff --cached --name-only)
if($LASTEXITCODE -ne 0){throw 'Cannot inspect staged files'}
foreach($name in $staged){if($name -and $name -notin $allow){throw "Unrelated staged file: $name. Preserve it; handle staging manually first."}}
$branch=(& git branch --show-current).Trim()
if($LASTEXITCODE -ne 0 -or -not $branch){throw 'Need an attached branch'}
& gh auth status
if($LASTEXITCODE -ne 0){throw 'GitHub authentication required'}
# Git pathspec files do NOT understand comments. Pass the filtered array.
Invoke-GitChecked -GitArgs (@('--literal-pathspecs','add','--') + $allow)
& git diff --cached --quiet
if($LASTEXITCODE -eq 1){Invoke-GitChecked -GitArgs @('commit','-m','A: freeze StockNet-style US sensitivity inputs and temporal alignment')}
elseif($LASTEXITCODE -ne 0){throw 'Cannot inspect staged diff'}
$commit=(& git rev-parse HEAD).Trim()
if($LASTEXITCODE -ne 0){throw 'Cannot read commit'}
Invoke-GitChecked -GitArgs @('push','origin',"HEAD:refs/heads/$branch")
& gh release view $tag --repo $repo *> $null
if($LASTEXITCODE -eq 0){throw 'Release already exists. Refuse to replace assets or tags.'}
$assets=@($files | ForEach-Object {Join-Path 'deliverables' $_})
& gh release create $tag @assets --repo $repo --target $commit --title 'A StockNet-style US sensitivity v1' --notes-file 'deliverables\A_stocknet_release.md'
if($LASTEXITCODE -ne 0){throw 'Release creation failed. Preserve output; do not force-push.'}
$receipt=@{commit=$commit;branch=$branch;tag=$tag;url="https://github.com/$repo/releases/tag/$tag"} | ConvertTo-Json
[IO.File]::WriteAllText((Join-Path $root 'deliverables\A_stocknet_upload_receipt.json'),$receipt,[Text.UTF8Encoding]::new($false))
Write-Output $receipt
Get-Content -LiteralPath 'deliverables\A_stocknet_to_B.txt' -Raw -Encoding UTF8
Get-Content -LiteralPath 'deliverables\A_stocknet_to_C.txt' -Raw -Encoding UTF8
