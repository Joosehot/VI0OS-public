# champmm: the matrix product built ON THE CHAMPION, the 4-chain loop of multiply-adds on registers
# (crates/vi0-arch/src/champmm.rs): every thread brings what it needs into registers and then runs a
# long run of multiply-adds on registers only. Register tiles (8 x 8, 8 x 4, 4 x 4, 4 x 8), shared-
# memory tiles in two buffers (A transposed), every load 128 bits, one barrier a tile; no work queue.
# 8192 x 8192 x 8192, ONE run: a small autotune (8 settings, each launched 12 times and compared with
# the processor; a setting that is not right STOPS the run), then the fastest measured exactly as
# bench_stable measures. Run as administrator, right after a power cycle of the machine. ~4 minutes.
#
#   powershell -ExecutionPolicy Bypass -File scripts\champmm.ps1
#
# It loads VO's driver if it is not loaded and never unloads it. Do not close the window.
# The log: logs\hwoot.txt, copied to logs\hw\champmm-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'champmm: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "champmm: $exe is not built (cargo build --release)."; exit 2 }

Write-Host ("champmm: kernel = champmm (crates/vi0-arch/src/champmm.rs), commit = " + (& git -C $root log -1 --format='%h %s'))
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --champmm
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\champmm-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "champmm: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'chosen:|CHAMPMM.*(RIGHT|WRONG)|STOPPED|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "champmm: exit code $code; no log at $log"
}
exit $code
