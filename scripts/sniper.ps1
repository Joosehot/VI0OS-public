# sniper: Sniper Gun steps 1 and 3 in one start of the card (no other job on the card).
# STEP 1, THE SCOUT: the champion (the 4-chain FMA loop, fmaloop) and the product on it (champmm),
#   each with and without the stage timing: time a stage, firing against waiting, registers and
#   computed occupancy.
# STEP 3, THE GUN: the Sniper Gun (crates/vi0-arch/src/snipermm.rs: register tiles, 2 or 3 shared
#   buffers with two tiles' loads in flight, padding against bank conflicts): its autotune list,
#   each setting 12 launches compared with the processor (a wrong one STOPS the run), then the best
#   measured exactly as bench_stable measures, and the best again with the stage timing.
# 8192 x 8192 x 8192. Run as administrator, right after a power cycle of the machine. ~10 minutes.
#
#   powershell -ExecutionPolicy Bypass -File scripts/sniper.ps1
#
# It loads VO's driver if it is not loaded and never unloads it. Do not close the window.
# The log: logs/hw/boot.txt, copied to logs/hw/sniper-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'champmm: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "champmm: $exe is not built (cargo build --release)."; exit 2 }

Write-Host ("sniper: kernels = fmaloop, champmm, snipermm (crates/vi0-arch/src), commit = " + (& git -C $root log -1 --format='%h %s'))
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --sniper --scout
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\sniper-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "sniper: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'chosen:|SCOUT.*(RIGHT|WRONG)|SNIPER.*(RIGHT|WRONG)|STAGES|STOPPED|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "sniper: exit code $code; no log at $log"
}
exit $code
