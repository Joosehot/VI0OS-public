# bench_stable: THE FIXED MEASUREMENT of VO's own GPU kernels. Run as administrator, right after a
# power cycle of the machine (the card must be fresh: no firmware running on it).
#
#   powershell -ExecutionPolicy Bypass -File scripts\bench_stable.ps1
#
# THE METHOD IS FIXED. Do not change what is measured or how, here or in the `--bench-stable`
# part of src/card.rs: figures from different days must stay comparable. A new question gets a
# new mode and a new script.
#
# The method:
#   - Every floating-point kernel VO has, each run IN FULL at 4096 and 8192 (one launch is the
#     whole kernel at that size):
#       1. PLAIN float matmul            (fpkernels::matmul, blocks 32 x 8)
#       2. TUNED float matmul            (fpmatmul, 4 accumulators, blocks 16 x 16, real scheduling)
#       3. GLADIATOR matmul, 2-bit       (ticketmm on the tuned product, real scheduling)
#       4. GLADIATOR matmul, 4-bit
#       5. FMA loop on registers, 1 chain   (fmaloop, N x N threads; no memory in the loop)
#       6. FMA loop on registers, 4 chains
#       7. FMA loop + tickets (gladiator), 1 chain
#   - Before timing, one launch of the kernel is compared with the processor, bit for bit (64
#     words). A kernel that is not right is not timed.
#   - Then the kernel is launched over and over, the card's queue never empty, for 70 s of the
#     card's own clock. The first 10 s are warm-up and left out; the 60 s after are the measure.
#   - Time is the card's: the nanosecond stamp in each launch's completion mark. A sample is one
#     whole launch. Reported: median, lowest, highest teraflops (a multiply-add = 2 operations).
#   - The clock: the SM cycle counter read on the card right before and right after each run.
#   - Compared with 29.15 teraflops (RTX 4070 single-precision peak: 5888 x 2 x 2475.4 MHz) and
#     with the peak at the measured clock.
#   - Gladiators: REAL operations executed and EFFECTIVE operations, both printed.
#   - The same 64 words are compared with the processor again after the run.
#
# It loads VO's driver if it is not loaded and never unloads it. It takes about 20 minutes. Do not
# close the window. Afterwards the card stays as the run left it until the next power cycle.
# The whole log: logs\hw\boot.txt, copied to logs\hw\bench_stable-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'bench_stable: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "bench_stable: $exe is not built (cargo build --release)."; exit 2 }

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --bench-stable
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\bench_stable-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "bench_stable: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'BENCH_STABLE|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "bench_stable: exit code $code; no log at $log"
}
exit $code
