# fed_one: ONE kernel at ONE size: the 4-bit gladiator feeding the 4-chain FMA loop
# (crates/vi0-arch/src/fedloop.rs; each weight opened once a tile and used 64 times), 8192 x 8192
# threads, measured exactly as bench_stable measures. Run as administrator, right after a power
# cycle. About 4 minutes. Do not close the window. It never unloads VO's driver.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'fed_one: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "fed_one: $exe is not built (cargo build --release)."; exit 2 }

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --fed-one
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\fed_one-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "fed_one: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "fed_one: exit code $code; no log at $log"
}
exit $code
