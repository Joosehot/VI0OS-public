# bench_fed: the gladiators on top of the 4-chain multiply-add loop (crates/vi0-arch/src/fedloop.rs),
# measured exactly as bench_stable measures (see scripts/bench_stable.ps1: one launch compared with
# the processor first, then 70 s without a pause by the card's clock, the first 10 s left out, a
# clock probe before and after). Run as administrator, right after a power cycle of the machine.
#
#   powershell -ExecutionPolicy Bypass -File scriptsench_fed.ps1
#
# 8192 x 8192 threads, 16384 multiply-adds a thread in every kernel:
#   - the 4-chain FMA loop alone (bench_stable's kernel, unchanged)
#   - the loop fed by 2-bit, 4-bit and 8-bit tickets: bags loaded 128 bits at a time from the card's
#     memory, every ticket opened once a tile into a register, each weight then used 64 times
#   - 4-bit with each weight used 16 and 256 times; 4-bit without asking for the next bag ahead
#
# It loads VO's driver if it is not loaded and never unloads it. About 10 minutes. Do not close the
# window. The whole log: logs\hwoot.txt, copied to logs\hwench_fed-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'bench_fed: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "bench_fed: $exe is not built (cargo build --release)."; exit 2 }

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --bench-fed
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\bench_fed-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "bench_fed: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'BENCH_STABLE|cycle counter's rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "bench_fed: exit code $code; no log at $log"
}
exit $code
