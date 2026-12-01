# The 30 INT2/4 fixes (2026-12-01; crates/vi0-arch/tests/int24_fixes.rs holds the same list): the
# master (tcgemm --v 2 ... --s4 --int2) plus one change each, 8192^3 on INT2 data. Every run checks
# first (4096 words against the CPU, a second launch equal word for word; a wrong fix stops itself),
# then --launches L back to back (the quick measure; the best ones get the one-minute run after).
# The master runs before, between every 10 and after, to show drift (the card warms up).
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_int24_fixes.ps1 [-Launches 1000] [-Only I1,R5]
param([int]$Launches = 1000, [string[]]$Only = @())
$root = Split-Path -Parent $PSScriptRoot
$c = Join-Path $root 'tools\tcprobe\target\release\tcgemm.exe'
$dir = Join-Path $root ("logs\int24_fixes\{0}" -f (Get-Date -Format 'yyyyMMdd-HHmmss')); New-Item -ItemType Directory -Force $dir | Out-Null
$master = '--v 2 --swizzle --stages 4 --spread --prefetch --midbar --raster 16 --serpentine --imma-delay 8 --s4 --int2'
$fixes = [ordered]@{
    'I1 stg64' = "$master --stg64"
    'I2 store-ef' = "$master --store-ef"
    'I3 epi-nops 1' = "$master --epi-nops 1"
    'I4 serp-imma' = "$master --serp-imma"
    'I4b serp-imma + reuse' = "$master --serp-imma --reuse"
    'I5 midbar-at 16' = "$master --midbar-at 16"
    'I5b midbar-at 24' = "$master --midbar-at 24"
    'I6 spread-where 1' = "$master --spread-where 1"
    'I6b spread-where 2' = "$master --spread-where 2"
    'I7 early-sb' = "$master --early-sb"
    'R1 imma-delay 4' = $master.Replace('--imma-delay 8', '--imma-delay 4')
    'R2 imma-delay 6' = $master.Replace('--imma-delay 8', '--imma-delay 6')
    'R3 imma-delay 10' = $master.Replace('--imma-delay 8', '--imma-delay 10')
    'R4 imma-delay 12' = $master.Replace('--imma-delay 8', '--imma-delay 12')
    'R5 reuse' = "$master --reuse"
    'R6 raster 8' = $master.Replace('--raster 16', '--raster 8')
    'R7 raster 32' = $master.Replace('--raster 16', '--raster 32')
    'R8 spread-every 3' = "$master --spread-every 3"
    'R9 spread-every 4' = "$master --spread-every 4"
    'R10 spread-every 6' = "$master --spread-every 6"
    'R11 spread-every 8' = "$master --spread-every 8"
    'R12 pre-at 8' = "$master --pre-at 8"
    'R13 pre-at 24' = "$master --pre-at 24"
    'R14 light-stores' = "$master --light-stores"
    'R15 l2' = "$master --l2"
    'R16 jmajor' = "$master --jmajor"
    'R17 xprefetch' = "$master --xprefetch"
    'R18 pad 1' = "$master --pad 1"
    'R19 pad 5' = "$master --pad 5"
    'R20 no serpentine raster' = $master.Replace(' --serpentine', '')
}
$summary = Join-Path $dir 'summary.txt'
function Run-One([string]$name, [string]$argline) {
    $tag = ($name -replace '[^A-Za-z0-9]+', '_')
    $a = ($argline + " --launches $Launches").Split(' ', [StringSplitOptions]::RemoveEmptyEntries)
    $out = & $c @a 2>&1 | ForEach-Object { "$_" }
    $out | Set-Content (Join-Path $dir "$tag.txt")
    $ok = if ($out -match 'RIGHT, 4096 of 4096' -and $out -match 'differs in 0 of') { 'RIGHT' } else { 'WRONG or failed' }
    $line = ($out | Select-String 'tera-ops over all of them') | Select-Object -Last 1
    $tops = if ($line) { ($line.Line -split 'of them ')[1] } else { '-' }
    $row = "{0,-28} {1,-16} {2}" -f $name, $ok, $tops
    $row | Add-Content $summary
    $row
}
"tcgemm INT2/4 fixes, 8192^3, INT2 data, $Launches launches each; tera-ops over all launches" | Set-Content $summary
$i = 0
Run-One 'master (before)' $master
foreach ($name in $fixes.Keys) {
    if ($Only.Count -gt 0 -and -not ($Only | Where-Object { $name.StartsWith("$_ ") })) { continue }
    Run-One $name $fixes[$name]
    $i++
    if ($i % 10 -eq 0) { Run-One "master (after $i)" $master }
}
Run-One 'master (after)' $master
"summary: $summary"
