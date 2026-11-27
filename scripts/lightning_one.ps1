# lightning_one: Lightning step 1, the register-tiled float matmul (crates/vi0-arch/src/tilemm.rs): each
# thread computes a tile of outputs (1 x 4, 4 x 4, 8 x 4, 8 x 8), every loaded value used many times.
# Measured exactly as bench_stable measures (scripts/bench_stable.ps1), at 4096 and 8192, beside the
# tuned float matmul. Run as administrator, right after a power cycle of the machine.
#
#   powershell -ExecutionPolicy Bypass -File scripts\lightning1.ps1
#
# It loads VO's driver if it is not loaded and never unloads it. ONE kernel (tile 8 x 8, blocks 16 x 16) at ONE size (8192). About 4 minutes. Do not close the
# window. The whole log: logs\hwoot.txt, copied to logs\hw\lightning1-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'lightning_one: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "lightning_one: $exe is not built (cargo build --release)."; exit 2 }

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --lightning-one
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\lightning_one-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "lightning_one: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'BENCH_STABLE|cycle counter's rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "lightning_one: exit code $code; no log at $log"
}
exit $code
