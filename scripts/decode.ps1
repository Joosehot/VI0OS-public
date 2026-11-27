# decode: the decode shape, y = W x with W of N x N (N = 4096 and 8192): plain 32-bit floats and
# gladiator tickets of 2, 4 and 8 bits, one thread a row. Measured as bench_stable measures
# (scripts/bench_stable.ps1): one launch compared with the processor first, then 70 s without a
# pause by the card's clock, the first 10 s left out. A product takes well under a millisecond, so
# 64 launches are kept waiting on the card. Run as administrator, right after a power cycle.
#
#   powershell -ExecutionPolicy Bypass -File scripts\decode.ps1
#
# It loads VO's driver if it is not loaded and never unloads it. About 12 minutes. Do not close the
# window. The whole log: logs\hwoot.txt, copied to logs\hw\decode-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'decode: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "decode: $exe is not built (cargo build --release)."; exit 2 }

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --decode
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\decode-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "decode: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'DECODE|by counting|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "decode: exit code $code; no log at $log"
}
exit $code
