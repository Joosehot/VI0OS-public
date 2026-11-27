# lossless_one: ONE kernel at ONE size: the lossless 16-bit gladiator (BF16 weights: sign and
# mantissa kept, the exponent Huffman-coded; crates/vi0-arch/src/lossless.rs and bf16mv.rs) in the
# decode shape, 8192 x 8192 times a vector, one thread a row. One launch is compared with the
# processor's sum over the UNCOMPRESSED weights (64 rows, every bit), then the kernel is measured as
# bench_stable measures. The weights are TEST weights (random sign and mantissa, exponents of a bell
# shape), not a model's. Run as administrator, right after a power cycle of the machine.
#
#   powershell -ExecutionPolicy Bypass -File scripts\lossless_one.ps1
#
# The host writes the coded exponents into the card's memory word by word, which takes a while
# before the first launch. Do not close the window. It never unloads VO's driver.
# The log: logs\hwoot.txt, copied to logs\hw\lossless_one-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'lossless_one: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "lossless_one: $exe is not built (cargo build --release)."; exit 2 }

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --lossless-one
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\lossless_one-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "lossless_one: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'lossless:|BIT-EXACT|DECODE|by counting|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "lossless_one: exit code $code; no log at $log"
}
exit $code
