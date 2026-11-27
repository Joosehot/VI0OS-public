# champ_tickets: the matrix product on the champion loop (crates/vi0-arch/src/champmm.rs) with W as
# 2-bit GLADIATOR TICKETS, EVERY WEIGHT OPENED ONCE A BLOCK OF C: for a tile of 16 steps one thread a
# row loads the one word of the row's 16 tickets, opens them with four lookups in a byte table and
# stores the 16 floats into the block's shared tile, where all the block's threads use them.
# 8192 x 8192 x 8192: 4 settings, each launched 12 times and compared with the processor (a setting
# that is not right STOPS the run), then the fastest measured exactly as bench_stable measures.
# Run as administrator, right after a power cycle of the machine. About 3 minutes.
#
#   powershell -ExecutionPolicy Bypass -File scripts\champ_tickets.ps1
#
# It loads VO's driver if it is not loaded and never unloads it. Do not close the window.
# The log: logs\hwoot.txt, copied to logs\hw\champ_tickets-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'champ_tickets: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "champmm: $exe is not built (cargo build --release)."; exit 2 }

Write-Host ("champ_tickets: kernel = champmm with tickets (crates/vi0-arch/src/champmm.rs), commit = " + (& git -C $root log -1 --format='%h %s'))
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --champ-tickets
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\champ_tickets-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "champ_tickets: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'chosen:|CHAMPMM.*(RIGHT|WRONG)|STOPPED|BENCH_STABLE|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "champ_tickets: exit code $code; no log at $log"
}
exit $code
