param([string]$XeLaTeX='xelatex',[string]$BibTeX='bibtex')
$ErrorActionPreference='Stop'
$root=(Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$build=Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force -Path $build|Out-Null
$oldInputs=$env:TEXINPUTS
$oldBst=$env:BSTINPUTS
Push-Location -LiteralPath $root
try {
    $env:TEXINPUTS=(Join-Path $PSScriptRoot 'template//')+';'+$oldInputs
    $env:BSTINPUTS=(Join-Path $PSScriptRoot 'template//')+';'+$oldBst
    $tex='report/member_a/a_preview.tex'
    $argsTex=@('-interaction=nonstopmode','-halt-on-error','-output-directory=report/member_a/build',$tex)
    & $XeLaTeX @argsTex > (Join-Path $build 'compile_first.txt')
    if($LASTEXITCODE -ne 0){throw 'First XeLaTeX pass failed.'}
    & $BibTeX 'report/member_a/build/a_preview' > (Join-Path $build 'bibtex.txt')
    if($LASTEXITCODE -ne 0){throw 'BibTeX failed.'}
    & $XeLaTeX @argsTex > (Join-Path $build 'compile_second.txt')
    if($LASTEXITCODE -ne 0){throw 'Second XeLaTeX pass failed.'}
    & $XeLaTeX @argsTex > (Join-Path $build 'compile_final.txt')
    if($LASTEXITCODE -ne 0){throw 'Final XeLaTeX pass failed.'}
    Copy-Item -LiteralPath (Join-Path $build 'a_preview.pdf') -Destination (Join-Path $PSScriptRoot 'a_preview.pdf') -Force
    Write-Output 'Compiled A-only preview. B must recheck the full 8-page body limit after merging.'
} finally {
    Pop-Location
    $env:TEXINPUTS=$oldInputs
    $env:BSTINPUTS=$oldBst
}
