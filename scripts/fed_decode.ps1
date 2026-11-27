# fed_decode: the gladiators DECODING on the 4-chain FMA loop (crates/vi0-arch/src/fedloop.rs):
# every weight comes from a ticket loaded from the card's memory (128-bit bags), is opened and
# used ONCE (the decode case), 2-, 4- and 8-bit tickets, 8192 x 8192 threads, 16384 multiply-adds a
# thread. Measured exactly as bench_stable measures. Run as administrator, right after a power
# cycle. About 6 minutes. Do not close the window. It never unloads VO's driver.
#
#   powershell -ExecutionPolicy Bypass -File scriptsed_decode.ps1
#
# The log: logs\hwoot.txt, copied to logs\hwed_decode-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'fed_decode: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "fed_decode: $exe is not built (cargo build --release)."; exit 2 }

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --fed-decode
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\fed_decode-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "fed_decode: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'DECODE|by counting|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "fed_decode: exit code $code; no log at $log"
}
exit $code
