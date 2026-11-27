# lightning1_fed: both measurements in one start of the card, so one power cycle serves both:
# first Lightning step 1 (scripts/lightning1.ps1), then the gladiators on the 4-chain loop
# (scripts/bench_fed.ps1). Same method as bench_stable. Run as administrator, right after a power
# cycle. About 28 minutes. Do not close the window. It never unloads VO's driver.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'lightning1_fed: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "lightning1_fed: $exe is not built (cargo build --release)."; exit 2 }

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --lightning1 --bench-fed
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\lightning1_fed-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "lightning1_fed: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "lightning1_fed: exit code $code; no log at $log"
}
exit $code
