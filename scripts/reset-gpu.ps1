# Bring the NVIDIA card back to its power-on state without restarting Windows, so that VO's
# firmware boot (FWSEC first) can run again.
#
#   powershell -File scripts/reset-gpu.ps1                 reset the card by the method that works (see $Default below)
#   powershell -File scripts/reset-gpu.ps1 -Method bus     one method: pnp, flr, pm or bus
#   powershell -File scripts/reset-gpu.ps1 -Verify         reset, run FWSEC, reset, run FWSEC: twice in a row, no restart
#   powershell -File scripts/reset-gpu.ps1 -Investigate    try the methods in order (pnp, flr, pm, bus) and say which
#                                                          one leaves the card fresh; verify the first that does
#   powershell -File scripts/reset-gpu.ps1 -State          only read and print the card's state
#
# It asks for administrator rights itself. Nothing here writes to the card's VBIOS or any flash:
# the methods use Windows' own device enable/disable and standard PCI configuration registers of
# the card and of the bridge above it. Everything is logged to logs\hw\reset-gpu.txt.
#
# The methods:
#   pnp  enable the device in Windows and disable it again. The device is kept disabled so that
#        NVIDIA's own driver leaves the card alone; enabling it lets that driver take the card for
#        a moment. Whether the card is fresh afterwards is for the card to show.
#   flr  PCI Express Function Level Reset, if the card says it supports it.
#   pm   power state D3hot and back to D0.
#   bus  a secondary bus reset from the bridge above the card. It resets both functions of the
#        card, so the card's HD audio device is disabled in Windows for the moment of the reset.
param([string]$Method = '', [switch]$Verify, [switch]$Investigate, [switch]$State)
$ErrorActionPreference = 'Stop'
$Default = 'bus'   # the method used when none is named; set from what -Investigate found on this machine
$root = Split-Path -Parent $PSScriptRoot
$vi0os = Join-Path $root 'target\release\vi0os.exe'
$log = Join-Path $root 'logs\hw\reset-gpu.txt'

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    $pass = @('-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath)
    if ($Method) { $pass += @('-Method', $Method) }
    if ($Verify) { $pass += '-Verify' }
    if ($Investigate) { $pass += '-Investigate' }
    if ($State) { $pass += '-State' }
    $p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList $pass
    exit $p.ExitCode
}

Set-Location $root
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
function Say([string]$text) { Write-Host $text; Add-Content -Path $log -Value $text -Encoding utf8 }
function Run([string[]]$arguments) {
    # Runs vi0os, logs what it prints, returns its lines; $script:code holds its exit code.
    $lines = & $vi0os @arguments 2>&1 | ForEach-Object { "$_" }
    $script:code = $LASTEXITCODE
    foreach ($l in $lines) { Say "    $l" }
    return $lines
}
function Fresh { Run @('card', 'reset', '--method', 'state') | Out-Null; return ($script:code -eq 0) }
function Device([string]$pattern) { Get-PnpDevice | Where-Object { $_.InstanceId -match $pattern } | Select-Object -First 1 }

function Reset-By([string]$m) {
    Say "== method $m =="
    if ($m -eq 'pnp') {
        $card = Device 'PCI\\VEN_10DE&DEV_2786'
        if (-not $card) { Say '  Windows shows no such device.'; return $false }
        Say "  the device: $($card.InstanceId), status $($card.Status), problem $($card.Problem)"
        Say '  enabling it (NVIDIA''s own driver takes the card) ...'
        & pnputil /enable-device "$($card.InstanceId)" 2>&1 | ForEach-Object { Say "    $_" }
        $until = (Get-Date).AddSeconds(30)
        do { Start-Sleep -Milliseconds 500; $card = Device 'PCI\\VEN_10DE&DEV_2786' } while ($card.Status -ne 'OK' -and (Get-Date) -lt $until)
        Say "  after enabling: status $($card.Status), problem $($card.Problem)"
        Start-Sleep -Seconds 5
        Say '  disabling it again ...'
        & pnputil /disable-device "$($card.InstanceId)" 2>&1 | ForEach-Object { Say "    $_" }
        $until = (Get-Date).AddSeconds(30)
        do { Start-Sleep -Milliseconds 500; $card = Device 'PCI\\VEN_10DE&DEV_2786' } while ($card.Problem -ne 'CM_PROB_DISABLED' -and (Get-Date) -lt $until)
        Say "  after disabling: status $($card.Status), problem $($card.Problem)"
        if ($card.Problem -ne 'CM_PROB_DISABLED') { Say '  THE DEVICE IS NOT DISABLED AGAIN: NVIDIA''s driver may still hold the card. Stopping.'; exit 2 }
        Start-Sleep -Seconds 2
        return (Fresh)
    }
    $audio = $null
    if ($m -eq 'bus') {
        $audio = Device 'PCI\\VEN_10DE&DEV_22BC'
        if ($audio -and $audio.Problem -ne 'CM_PROB_DISABLED') {
            Say "  disabling the card's HD audio device in Windows for the reset ($($audio.InstanceId)) ..."
            & pnputil /disable-device "$($audio.InstanceId)" 2>&1 | ForEach-Object { Say "    $_" }
            Start-Sleep -Seconds 2
        } else { $audio = $null }
    }
    Run @('card', 'reset', '--method', $m) | Out-Null
    $ok = ($script:code -eq 0)
    if ($audio) {
        Say '  enabling the HD audio device again ...'
        & pnputil /enable-device "$($audio.InstanceId)" 2>&1 | ForEach-Object { Say "    $_" }
    }
    return $ok
}

function Fwsec {
    Say '== FWSEC =='
    $lines = Run @('card', 'fwsec', '--yes')
    return [bool]($lines | Where-Object { $_ -match 'FWSEC RAN AND SUCCEEDED' })
}

function Verify-By([string]$m) {
    # Reset, FWSEC, reset, FWSEC: the card must come back fresh and take FWSEC both times.
    foreach ($time in 1, 2) {
        if (-not (Reset-By $m)) { Say "VERIFY: time ${time}: the card is NOT fresh after method $m."; return $false }
        if (-not (Fwsec)) { Say "VERIFY: time ${time}: the card looked fresh after method $m, but FWSEC did NOT succeed."; return $false }
        Say "VERIFY: time ${time}: reset by $m, then FWSEC ran and succeeded."
    }
    return $true
}

Say ''
Say "==== reset-gpu.ps1, $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===="
# VO's driver must be loaded, and of the build that reaches the bridge.
$svc = sc.exe query vogpu 2>&1 | Out-String
if ($svc -notmatch 'RUNNING') {
    Say "VO's driver is not loaded: loading it."
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'windrv.ps1') -Load | ForEach-Object { Say "    $_" }
}

if ($State) { $fresh = Fresh; Say "The card looks fresh: $fresh"; exit [int](-not $fresh) }

if ($Investigate) {
    # This script never unloads VO's driver: on 2026-11-27 an unload while the card's firmware was
    # running crashed the machine (the card went on writing into memory the driver had freed).
    # The bus method needs the build of the driver that reaches the bridge; build it (windrv.ps1
    # -Build) while the driver is not loaded, that is, after a restart and before -Load.
    $found = ''
    foreach ($m in 'pnp', 'flr', 'pm', 'bus') {
        $ok = Reset-By $m
        Say "INVESTIGATION: method ${m}: the card looks fresh afterwards: $ok"
        if ($ok) {
            if (Verify-By $m) { $found = $m; break }
            Say "INVESTIGATION: method $m did not pass the twice-in-a-row FWSEC test."
        }
    }
    if ($found) { Say "INVESTIGATION: METHOD '$found' RETURNS THE CARD TO A STATE IN WHICH FWSEC RUNS, TWICE IN A ROW, WITHOUT A RESTART." } else { Say 'INVESTIGATION: NO METHOD TRIED RETURNS THE CARD TO ITS POWER-ON STATE.' }
    Say "The log is in $log"
    exit [int](-not $found)
}

$m = if ($Method) { $Method } else { $Default }
$ok = if ($Verify) { Verify-By $m } else { Reset-By $m }
Say $(if ($ok) { "DONE: the card is reset (method $m)." } else { "FAILED: method $m did not leave the card fresh." })
exit [int](-not $ok)
