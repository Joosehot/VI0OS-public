# matmul20: the WIDE Lightning matmul (crates/vi0-arch/src/lightmm.rs with `wide`): register tiles,
# shared-memory tiles in two buffers with A stored transposed, a fetch crew, 128-bit loads from the
# card's memory and from shared memory, one barrier a tile; NO work queue. 8192 x 8192 x 8192.
# A small autotune (8 settings, each launched 12 times and compared with the processor: a setting
# that is not right STOPS the run), then the fastest measured exactly as bench_stable measures.
# Run as administrator, right after a power cycle of the machine. About 4 minutes.
#
#   powershell -ExecutionPolicy Bypass -File scripts\matmul20.ps1
#
# It loads VO's driver if it is not loaded and never unloads it. Do not close the window.
# The log: logs\hwoot.txt, copied to logs\hw\matmul20-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'matmul20: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "matmul20: $exe is not built (cargo build --release)."; exit 2 }

Write-Host ("matmul20: kernel = lightmm (wide), commit = " + (& git -C $root log -1 --format='%h %s'))
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --matmul20
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\matmul20-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "matmul20: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'chosen:|MATMUL20.*(RIGHT|WRONG)|STOPPED|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "matmul20: exit code $code; no log at $log"
}
exit $code
