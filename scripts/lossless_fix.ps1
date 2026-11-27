# lossless_fix: the decode fixes, measured on the card in one start (no other job on the card).
# 1. Lossless gladiators (BF16, the exponent Huffman-coded) feeding the 4-chain FMA loop
#    (crates/vi0-arch/src/lossloop.rs): segments of 64 decoded ONCE a tile into registers, the decode
#    table in shared memory; 8192 x 8192 threads; with and without the stage timing.
# 2. The decode GEMV 8192 x 8192 times a vector (crates/vi0-arch/src/gemvseg.rs), one kernel for every
#    kind of weights: FP32 and 2-bit gladiators as before (1 thread a row), then FIXED (8 threads a
#    row, 128 rows a block, x in shared memory): FP32, BF16, 2-bit gladiators (nibble table), lossless
#    gladiators; then three again with the stage timing.
# Every result is compared with the processor first (the lossless ones over the UNCOMPRESSED BF16
# weights, all 8192 rows); one wrong bit STOPS the run. Then each is measured as bench_stable
# measures. Test weights, not a model's. Run as administrator, right after a power cycle. ~15 min.
#
#   powershell -ExecutionPolicy Bypass -File scripts/lossless_fix.ps1
#
# It loads VO's driver if it is not loaded and never unloads it. Do not close the window.
# The log: logs/hw/boot.txt, copied to logs/hw/lossless_fix-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'champmm: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "champmm: $exe is not built (cargo build --release)."; exit 2 }

Write-Host ("lossless_fix: kernels = lossloop + gemvseg (crates/vi0-arch/src), commit = " + (& git -C $root log -1 --format='%h %s'))
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --lossless-fix
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\lossless_fix-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "lossless_fix: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'DECODE|BIT-EXACT|WRONG|STOPPED|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "lossless_fix: exit code $code; no log at $log"
}
exit $code
