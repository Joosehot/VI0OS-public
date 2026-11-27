# lightning: the Lightning matmul (crates/vi0-arch/src/lightmm.rs) at 8192 x 8192 x 8192: shared-memory
# tiles in two buffers, a fetch crew and workers, one barrier a tile, and optionally persistent blocks
# on a work queue. First the autotuner: 18 settings, each launched 12 times and compared with the
# processor; then the fastest right setting measured exactly as bench_stable measures (70 s without a
# pause by the card's clock, the first 10 s left out, a clock probe before and after).
# Run as administrator, right after a power cycle of the machine.
#
#   powershell -ExecutionPolicy Bypass -File scripts\lightning.ps1
#
# The barrier and the atomic add have never run on the card: a setting whose result is not the
# processor's is not measured. It loads VO's driver if it is not loaded and never unloads it. About
# 8 minutes. Do not close the window. The log: logs\hwoot.txt, copied to logs\hw\lightning-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'lightning: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "lightning: $exe is not built (cargo build --release)."; exit 2 }

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --lightning
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\lightning-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "lightning: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'chosen:|LIGHTNING setting.*(RIGHT|WRONG)|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "lightning: exit code $code; no log at $log"
}
exit $code
