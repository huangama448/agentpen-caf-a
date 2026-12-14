param([string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot))
# Native file checks only. No Python, external processes, network APIs or modules.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = [IO.Path]::GetFullPath($ProjectRoot)
$dest = Join-Path $root 'artifacts_stocknet_v1\US'
$manifest = Get-Content -LiteralPath (Join-Path $dest 'samples_manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($section in @($manifest.inputs, $manifest.outputs)) {
    foreach ($entry in $section.PSObject.Properties) {
        $actual = (Get-FileHash -LiteralPath (Join-Path $root $entry.Name) -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $entry.Value) { throw "SHA256 mismatch: $($entry.Name)" }
    }
}
$old = Get-Content -LiteralPath (Join-Path $root 'logs\a_formal_manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($entry in $old.outputs) {
    if ((Get-FileHash -LiteralPath (Join-Path $root $entry.path) -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) { throw "Original table changed: $($entry.path)" }
}
$cohort = @{}
foreach ($r in (Import-Csv -LiteralPath (Join-Path $dest 'cohort.csv') -Encoding UTF8)) { $cohort[$r.sid] = $r }
$raw = @{}
foreach ($ticker in @($cohort.Values | ForEach-Object {$_.ticker} | Sort-Object -Unique)) {
    $stem = switch ($ticker) { 'UNP' {'Unp'} 'SNAP' {'snap'} default {$ticker} }
    $file = Join-Path $root "data\raw\CMIN-Dataset\CMIN-US\price\raw\$stem.csv"
    $rows = @(Import-Csv -LiteralPath $file | Sort-Object Date)
    $map = @{}
    for ($i=0; $i -lt $rows.Count; $i++) {
        $map[$rows[$i].Date] = @{row=$rows[$i]; previous=$(if($i -gt 0){$rows[$i-1].Date}else{''})}
    }
    $raw[$ticker] = $map
}
$summaries = [ordered]@{}
foreach ($name in @('samples','samples_b3','samples_b5')) {
    $seen = @{}; $counts = @{train=0;val=0;test=0}; $empty=0; $lost=0
    $auditFile = Join-Path $dest ($name + '_audit.jsonl')
    foreach ($line in [IO.File]::ReadLines($auditFile, [Text.Encoding]::UTF8)) {
        $a = $line | ConvertFrom-Json
        if ($seen.ContainsKey($a.sid) -or -not $cohort.ContainsKey($a.sid)) { throw "Unexpected/duplicate SID: $($a.sid)" }
        $seen[$a.sid]=$true; $c=$cohort[$a.sid]; $counts[$c.split]++
        $t = [datetime]::ParseExact($c.target_date,'yyyy-MM-dd',[Globalization.CultureInfo]::InvariantCulture)
        $lower = $t.AddDays(-5).ToString('yyyy-MM-dd')
        if ($a.target_date -ne $c.target_date) { throw 'Target-date mismatch' }
        $source = $raw[$c.ticker]; $target = $source[$c.target_date]; $prev = $source[$target.previous]
        $movement = [double]::Parse($target.row.'Adj Close',[Globalization.CultureInfo]::InvariantCulture)/[double]::Parse($prev.row.'Adj Close',[Globalization.CultureInfo]::InvariantCulture)-1
        if ([math]::Abs($movement-[double]$a.target_return) -gt 1e-12 -or [math]::Abs($movement-[double]$c.target_return) -gt 1e-12) { throw 'Raw target return mismatch' }
        if (($movement -ge -.005 -and $movement -lt .0055) -or [int]($movement -gt 1e-7) -ne [int]$c.y) { throw 'Neutral/label rule mismatch' }
        $slots=@($a.prediction_trading_dates);$pd=@($a.price_dates);$fp=@($a.feature_previous_dates)
        if ($slots.Count -ne $pd.Count -or $slots.Count -lt 1 -or $slots.Count -gt 5 -or $slots[-1] -ne $c.target_date) { throw 'Malformed temporal trace' }
        for($i=0;$i -lt $slots.Count;$i++) {
            if ($source[$slots[$i]].previous -ne $pd[$i] -or $source[$pd[$i]].previous -ne $fp[$i] -or $pd[$i] -ge $c.target_date) { throw 'Price temporal leak/misalignment' }
            if ($slots[$i] -lt $t.AddDays(-4).ToString('yyyy-MM-dd')) { throw 'Prediction step outside calendar window' }
        }
        if ($pd[-1] -ne $c.asof_date -or @($a.auxiliary_target_dates).Count -ne $slots.Count-1) { throw 'As-of/auxiliary mismatch' }
        foreach($d in @($a.auxiliary_target_dates)) { if ($d -ge $c.target_date) { throw 'Main target entered auxiliary trace' } }
        $hd=@($a.headline_dates);$mapped=@($a.headline_prediction_dates)
        if ($hd.Count -ne $mapped.Count) { throw 'Malformed headline trace' }
        for($i=0;$i -lt $hd.Count;$i++) {
            if ($hd[$i] -lt $lower -or $hd[$i] -ge $c.target_date) { throw 'News date leak' }
            $expected = @($slots | Where-Object {$_ -gt $hd[$i]})[0]
            if ($mapped[$i] -ne $expected) { throw 'News prediction-step mismatch' }
        }
        if ($hd.Count -eq 0) {$empty++}
        if (-not $a.coverage_before_top10) { throw 'Missing daily corpus before top10' }
        if (-not $a.coverage_after_top10) {$lost++}
    }
    if ($seen.Count -ne $cohort.Count -or $empty -ne $manifest.views.$name.empty -or $lost -ne $manifest.views.$name.coverage_lost_after_top10) { throw 'Counts mismatch' }
    $summaries[$name]=[ordered]@{rows=$seen.Count;splits=$counts;empty=$empty;coverage_lost_after_top10=$lost;raw_target_and_date_traces_verified=$true}
    Write-Output "$name : $($seen.Count) rows verified"
}
$receipt=[ordered]@{status='PASS_NATIVE_FILE_AND_TRACE_CHECKS';checks=$summaries;original_six_tables_unchanged=$true;all_recorded_input_output_sha256_verified=$true;parquet_independent_column_reconstruction='PENDING_C_ACCEPTANCE: Python audit blocked by automatic approval review';no_python_or_network_used=$true}
$text=$receipt | ConvertTo-Json -Depth 15
[IO.File]::WriteAllText((Join-Path $dest 'native_file_audit.json'),$text,[Text.UTF8Encoding]::new($false))
[IO.File]::WriteAllText((Join-Path $root 'logs\a_stocknet_native_file_audit.json'),$text,[Text.UTF8Encoding]::new($false))
Write-Output 'Native file audit finished. Independent Parquet column audit remains pending C acceptance.'
