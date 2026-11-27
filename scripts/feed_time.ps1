# feed_time: where the time goes in the 2-bit gladiator feeding the 4-chain FMA loop
# (crates/vi0-arch/src/fedloop.rs), counted INSIDE the kernel: every thread reads its SM's cycle
# counter at the end of each stage (setup, FEEDING = bag asked and tickets opened, multiply-adds,
# store). Six kernels at 8192 x 8192: as in run 50; with groups of 16 weights (fewer registers);
# with groups of 16 and the nibble table (two tickets a conflict-free 64-bit lookup); each with
# every weight used once and 64 times. Each is compared with the processor first, then measured
# exactly as bench_stable measures. Run as administrator, right after a power cycle.
# About 9 minutes. Do not close the window. It never unloads VO's driver.
#
#   powershell -ExecutionPolicy Bypass -File scripts/feed_time.ps1
#
# The log: logs/hw/boot.txt, copied to logs/hw/feed_time-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'feed_time: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "feed_time: $exe is not built (cargo build --release)."; exit 2 }

Write-Host ("feed_time: kernel = fedloop (crates/vi0-arch/src/fedloop.rs), commit = " + (& git -C $root log -1 --format='%h %s'))
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --feed-time
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\feed_time-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "feed_time: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'STAGES|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "feed_time: exit code $code; no log at $log"
}
exit $code
