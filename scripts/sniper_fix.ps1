# sniper_fix: run 54's Sniper Gun (tile 8 x 8, 8 x 16 threads, depth 16, groups of 8, 2 stages, pad 4,
# split columns, interleaved loads) with the three fixes of the register-bank diagnosis added in turn:
# BANKS (no multiply-add reads all three sources from one bank), REUSE (reuse flag on the shared a
# operand), PINNED SCOREBOARDS (the tile's global loads on one scoreboard, a step's shared loads on
# their own); each untimed and with the stage timing (cycles a multiply-add, FMA issue an SM).
# 8192 x 8192 x 8192. Each is compared with the processor first (a wrong one STOPS the run), then
# measured exactly as bench_stable measures. Run as administrator, right after a power cycle.
# About 11 minutes. Do not close the window. It never unloads VO's driver.
#
#   powershell -ExecutionPolicy Bypass -File scripts/sniper_fix.ps1
#
# The log: logs/hw/boot.txt, copied to logs/hw/sniper_fix-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'champmm: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "champmm: $exe is not built (cargo build --release)."; exit 2 }

Write-Host ("sniper_fix: kernel = snipermm (crates/vi0-arch/src), commit = " + (& git -C $root log -1 --format='%h %s'))
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --sniper-split
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\sniper_fix-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "sniper_fix: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'chosen:|SCOUT.*(RIGHT|WRONG)|SNIPER.*(RIGHT|WRONG)|STAGES|STOPPED|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "sniper_fix: exit code $code; no log at $log"
}
exit $code
