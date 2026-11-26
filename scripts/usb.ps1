# Puts the VI0OS kernel on a USB stick so that a real PC can start from it, and
# fetches what the kernel wrote there afterwards.
#
#   powershell -File scripts/usb.ps1 -Drive E          put VO on the stick in drive E:
#   powershell -File scripts/usb.ps1 -Drive E -Collect  copy the boot report back (to logs\hw)
#
# The stick is not formatted and nothing on it is removed: only \EFI\BOOT\BOOTX64.EFI
# is written (an older one is kept beside it as BOOTX64.OLD). The stick must already
# be FAT32, which is what PC firmware reads.
#
# On the PC: turn Secure Boot off in the firmware setup (VO's kernel is not signed),
# then choose the stick from the boot menu. VO writes \VO\REPORT.TXT (and the NVIDIA
# card's ROM as \VO\VBIOS.ROM) before it shows its prompt. A USB keyboard does not
# work in VO yet: when the prompt is on the screen the report is already on the
# stick, and the machine can be switched off from its power button.
param([Parameter(Mandatory = $true)][string]$Drive, [switch]$Collect)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$letter = $Drive.TrimEnd(':', '\').ToUpper()
if ($letter.Length -ne 1) { Write-Host "Give the stick's drive letter, for example -Drive E"; exit 1 }

$volume = Get-Volume -DriveLetter $letter -ErrorAction SilentlyContinue
if (-not $volume) { Write-Host "There is no drive ${letter}:"; exit 1 }
if ($volume.DriveType -ne 'Removable') {
    Write-Host "${letter}: is not a removable drive (Windows calls it $($volume.DriveType)). Nothing was written."
    exit 1
}

if ($Collect) {
    $from = "${letter}:\VO"
    if (-not (Test-Path $from)) { Write-Host "There is no \VO folder on ${letter}: VO has not written a report there."; exit 1 }
    $to = Join-Path $root 'logs\hw'
    New-Item -ItemType Directory -Force $to | Out-Null
    Copy-Item (Join-Path $from '*') $to -Force
    Get-ChildItem $to | ForEach-Object { Write-Host ("{0,10} bytes  {1}" -f $_.Length, $_.FullName) }
    exit 0
}

if ($volume.FileSystem -ne 'FAT32') {
    Write-Host "${letter}: is $($volume.FileSystem), and PC firmware starts only from FAT32."
    Write-Host "Format the stick as FAT32 in Windows (right-click the drive, Format) and run this again. Nothing was written."
    exit 1
}

Push-Location (Join-Path $root 'kernel')
cargo build --release
$built = $LASTEXITCODE
Pop-Location
if ($built -ne 0) { exit 1 }

$boot = "${letter}:\EFI\BOOT"
New-Item -ItemType Directory -Force $boot | Out-Null
$target = Join-Path $boot 'BOOTX64.EFI'
if (Test-Path $target) { Copy-Item $target (Join-Path $boot 'BOOTX64.OLD') -Force }
Copy-Item (Join-Path $root 'kernel\target\x86_64-unknown-uefi\release\vi0os-kernel.efi') $target -Force
Write-Host "VO is on ${letter}: ($((Get-Item $target).Length) bytes in \EFI\BOOT\BOOTX64.EFI)."
Write-Host "Eject the stick in Windows before pulling it out. On the PC: Secure Boot off, then start from the stick."
