# ccommander: the CCommander, run 55's Sniper Gun (banks, reuse, pinned scoreboards) with fix 4,
# FREE VRAM LOADS (no global load of a tile waits on scoreboard 5, i.e. on the tile's other global
# loads coming back from VRAM) and fix 5, STAY (bit 109 set on the groups' 512 multiply-adds, so
# their reuse flags count, as nvdisasm reads them). 8192 x 8192 x 8192, one kernel, untimed. It is
# compared with the processor first (a wrong one STOPS the run), then measured exactly as
# bench_stable measures, with the measured clock in the table. Run as administrator, right after a
# power cycle. About 2 minutes. Do not close the window. It never unloads VO's driver.
#
#   powershell -ExecutionPolicy Bypass -File scripts/ccommander.ps1
#
# The log: logs/hw/boot.txt, copied to logs/hw/ccommander-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'ccommander: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "ccommander: $exe is not built (cargo build --release)."; exit 2 }

Write-Host ("ccommander: kernel = CCommander (snipermm, crates/vi0-arch/src), commit = " + (& git -C $root log -1 --format='%h %s'))
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --ccommander
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\ccommander-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "ccommander: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'chosen:|SCOUT.*(RIGHT|WRONG)|(SNIPER|CCOMMANDER).*(RIGHT|WRONG)|STAGES|STOPPED|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "ccommander: exit code $code; no log at $log"
}
exit $code
