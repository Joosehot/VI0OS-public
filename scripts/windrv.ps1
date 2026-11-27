# VO's own Windows kernel driver (windrv\, vogpu.sys): build and sign it, load it, unload it.
#
#   powershell -File scripts/windrv.ps1 -Build     build it and sign it with VO's own test certificate
#   powershell -File scripts/windrv.ps1 -Load      load it (as administrator); then `vi0os card` works
#   powershell -File scripts/windrv.ps1 -Unload    unload it and remove its service (as administrator)
#   powershell -File scripts/windrv.ps1            what state things are in
#
# Windows loads a driver signed like this only in test-signing mode. docs/WINDRV.md
# tells how to turn that on and off, and what it costs.
param([switch]$Build, [switch]$Load, [switch]$Unload)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$sys = Join-Path $root 'windrv\out\vogpu.sys'
$service = 'vogpu'
$subject = 'CN=VO test signing'

function Admin { ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator) }
function TestSigning { (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control').SystemStartOptions -match 'TESTSIGNING' }

if ($Build) {
    Push-Location (Join-Path $root 'windrv')
    cargo build --release
    $built = $LASTEXITCODE
    Pop-Location
    if ($built -ne 0) { exit 1 }
    New-Item -ItemType Directory -Force (Split-Path $sys) | Out-Null
    try {
        Copy-Item (Join-Path $root 'windrv\target\release\vogpu.exe') $sys -Force
    } catch {
        Write-Host "The driver file is in use: the driver is loaded. Run this with -Unload (as administrator) first, then -Build again."
        exit 1
    }

    $cert = Get-ChildItem Cert:\CurrentUser\My | Where-Object { $_.Subject -eq $subject -and $_.NotAfter -gt (Get-Date) } | Select-Object -First 1
    if (-not $cert) {
        $cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject $subject -CertStoreLocation Cert:\CurrentUser\My -NotAfter (Get-Date).AddYears(5)
        Write-Host "Made VO's test certificate ($($cert.Thumbprint)) in this user's certificate store."
    }
    $signtool = Get-ChildItem 'C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe' | Sort-Object FullName | Select-Object -Last 1
    if (-not $signtool) { Write-Host 'signtool.exe was not found (it comes with the Windows SDK).'; exit 1 }
    & $signtool.FullName sign /q /fd SHA256 /sha1 $cert.Thumbprint $sys
    if ($LASTEXITCODE -ne 0) { Write-Host 'Signing failed.'; exit 1 }
    Write-Host "Built and signed: $sys ($((Get-Item $sys).Length) bytes)."
    exit 0
}

if ($Load -or $Unload) {
    if (-not (Admin)) { Write-Host 'Loading and unloading a driver needs an administrator: start PowerShell as administrator and run this again.'; exit 1 }
}

if ($Unload) {
    # Unloading while firmware runs on the card crashed the machine once (2026-11-27, with the driver
    # as it then was). The driver now turns the card's bus mastering off before it frees its memory;
    # all the same, unload only when you must: a restart of the machine unloads it safely.
    sc.exe stop $service | Out-Null
    sc.exe delete $service | Out-Null
    Write-Host "VO's driver is unloaded and its service removed."
    exit 0
}

if ($Load) {
    if (-not (Test-Path $sys)) { Write-Host "There is no $sys yet: run this with -Build first."; exit 1 }
    if (-not (TestSigning)) {
        Write-Host 'Windows is not in test-signing mode, so it will refuse this driver. docs/WINDRV.md tells how to turn it on.'
        exit 1
    }
    sc.exe stop $service | Out-Null
    sc.exe delete $service | Out-Null
    sc.exe create $service type= kernel start= demand binPath= $sys | Out-Null
    $started = sc.exe start $service
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Windows did not start VO's driver:"
        $started | Where-Object { $_.Trim() } | ForEach-Object { Write-Host "  $_" }
        sc.exe delete $service | Out-Null
        exit 1
    }
    Write-Host "VO's driver is loaded. Try: target\release\vi0os.exe card"
    exit 0
}

Write-Host ("test-signing mode   " + $(if (TestSigning) { 'on' } else { 'off' }))
Write-Host ("Secure Boot         " + $(if ((Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\SecureBoot\State' -ErrorAction SilentlyContinue).UEFISecureBootEnabled -eq 1) { 'on (test-signing cannot be turned on while it is)' } else { 'off' }))
Write-Host ("driver file         " + $(if (Test-Path $sys) { "$sys, signature: $((Get-AuthenticodeSignature $sys).SignerCertificate.Subject)" } else { 'not built' }))
$state = sc.exe query $service 2>$null | Select-String 'STATE'
Write-Host ("driver              " + $(if ($state) { $state.ToString().Trim() } else { 'not loaded' }))
