# sniper_body: the Sniper Gun of run 55 (all three fixes: banks, reuse, pinned scoreboards) with the
# group loop's body made small: 1, 2 or 4 steps (64, 128 or 256 multiply-adds, 73, 141 or 277
# instructions a lap) instead of 8 (512, 549). The registers are held at the 8-step kernel's 242,
# so the occupancy is the same; nothing else changes. 8192 x 8192 x 8192. Each is compared with the
# processor first (a wrong one STOPS the run), then measured exactly as bench_stable measures, with
# the measured clock in the table. Run as administrator, right after a power cycle. About 5
# minutes. Do not close the window. It never unloads VO's driver.
#
#   powershell -ExecutionPolicy Bypass -File scripts/sniper_body.ps1
#
# The log: logs/hw/boot.txt, copied to logs/hw/sniper_body-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'champmm: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "champmm: $exe is not built (cargo build --release)."; exit 2 }

Write-Host ("sniper_body: kernel = snipermm (crates/vi0-arch/src), commit = " + (& git -C $root log -1 --format='%h %s'))
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --sniper-body
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\sniper_body-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "sniper_body: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'chosen:|SCOUT.*(RIGHT|WRONG)|SNIPER.*(RIGHT|WRONG)|STAGES|STOPPED|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "sniper_body: exit code $code; no log at $log"
}
exit $code
