# trace_tile: in-kernel cycle timing of every tile (round) of the loop. Run 55's Sniper Gun (tile
# 8 x 8, 8 x 16 threads, depth 16, groups of 8, 2 stages, pad 4, split columns, interleaved loads,
# banks, reuse, pinned scoreboards) and the champion (the 4-chain FMA loop, 8192 x 8192 threads,
# 1024 rounds of 16), each untraced and with the trace (the untraced one gives the trace's cost).
# The Sniper Gun's trace: 11 readings a tile, the warps of 64 blocks, all 512 tiles; the
# champion's: 2 readings a round, the warps of 64 blocks, all 1024 rounds. Each is compared with
# the processor first (a wrong one STOPS the run), then measured exactly as bench_stable measures,
# with the measured clock in the table. Run as administrator, right after a power cycle. About 7
# minutes. Do not close the window. It never unloads VO's driver.
#
#   powershell -ExecutionPolicy Bypass -File scripts/trace_tile.ps1
#
# The log: logs/hw/boot.txt, copied to logs/hw/trace_tile-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'champmm: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "champmm: $exe is not built (cargo build --release)."; exit 2 }

Write-Host ("trace_tile: kernels = snipermm and fmaloop (crates/vi0-arch/src), commit = " + (& git -C $root log -1 --format='%h %s'))
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --trace-tile
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\trace_tile-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "trace_tile: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'chosen:|SCOUT.*(RIGHT|WRONG)|SNIPER.*(RIGHT|WRONG)|STAGES|STOPPED|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "trace_tile: exit code $code; no log at $log"
}
exit $code
