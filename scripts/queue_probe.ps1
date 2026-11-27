# queue_probe: six small kernels that ask the card about the parts of the Lightning work queue,
# which gave wrong results in run 42 (crates/vi0-arch/src/queueprobe.rs): the atomic add; a store, a
# shared store, EXIT and the atomic add with an execution predicate; and the queue's loop in small.
# Each is compared with what the interpreter does, word for word, with the values logged. Nothing is
# timed. Run as administrator, right after a power cycle of the machine. About 2 minutes.
#
#   powershell -ExecutionPolicy Bypass -File scripts\queue_probe.ps1
#
# It loads VO's driver if it is not loaded and never unloads it. Do not close the window.
# The log: logs\hwoot.txt, copied to logs\hw\queue_probe-<time>.txt.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'queue_probe: run this as administrator.'; exit 2 }
$exe = Join-Path $root 'target\release\vi0os.exe'
if (-not (Test-Path $exe)) { Write-Host "queue_probe: $exe is not built (cargo build --release)."; exit 2 }

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load
Push-Location $root
try {
    & $exe card boot --yes --queue-probe
    $code = $LASTEXITCODE
} finally { Pop-Location }

$log = Join-Path $root 'logs\hw\boot.txt'
$copy = Join-Path $root ("logs\hw\queue_probe-{0}.txt" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Test-Path $log) {
    Copy-Item $log $copy
    Write-Host ''
    Write-Host "queue_probe: exit code $code; the log: $copy"
    Select-String -Path $copy -Pattern 'after \d+ ms: probe|cycle counter.s rate|^\s*\| ' | ForEach-Object { $_.Line }
} else {
    Write-Host "queue_probe: exit code $code; no log at $log"
}
exit $code
