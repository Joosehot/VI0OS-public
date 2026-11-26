# Puts the VI0OS kernel on a USB stick so that a real PC can start from it, and
# fetches what the kernel wrote there afterwards.
#
#   powershell -File scripts/usb.ps1 -Drive E          put VO on the stick in drive E:
#   powershell -File scripts/usb.ps1 -Drive E -Collect  copy the boot report back (to logs\hw)
#   powershell -File scripts/usb.ps1 -Drive E -Fwsec    as the first, and VO may run FWSEC on
#                                                       the NVIDIA card (the first thing that
#                                                       changes the card; without it VO only
#                                                       reports what a run would do)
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
param([Parameter(Mandatory = $true)][string]$Drive, [switch]$Collect, [switch]$Fwsec)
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

# NVIDIA's firmware for the card, when it has been fetched into firmware\ (it is not in
# the repository). Unchanged files, under the short names the kernel looks for, with
# NVIDIA's licence beside them as the licence asks.
$fw = Join-Path $root 'firmware\nvidia\ad104\gsp'
$names = [ordered]@{ 'booter_load-535.113.01.bin' = 'BOOTER.BIN'; 'booter_unload-535.113.01.bin' = 'UNLOAD.BIN'
    'bootloader-535.113.01.bin' = 'BOOTLDR.BIN'; 'gsp-535.113.01.bin' = 'GSP.BIN' }
if (Test-Path $fw) {
    $to = "${letter}:\VO\FW"
    New-Item -ItemType Directory -Force $to | Out-Null
    foreach ($name in $names.Keys) {
        $file = Join-Path $fw $name
        if (Test-Path $file) { Copy-Item $file (Join-Path $to $names[$name]) -Force } else { Write-Host "  missing: $file" }
    }
    Copy-Item (Join-Path $root 'firmware\LICENCE.nvidia') (Join-Path $to 'LICENCE.TXT') -Force
    Write-Host "NVIDIA's firmware files are in \VO\FW, with their licence."
} else {
    Write-Host "No firmware folder here, so the stick carries no NVIDIA firmware (VO reports it as not there)."
}
# The owner's word that VO may run FWSEC: a file the kernel looks for. Without -Fwsec it is taken away.
New-Item -ItemType Directory -Force "${letter}:\VO" | Out-Null
$go = "${letter}:\VO\FWSEC.GO"
if ($Fwsec) {
    Set-Content -Path $go -Value 'VO may run FWSEC on the NVIDIA card.' -Encoding ascii
    Write-Host "\VO\FWSEC.GO is on the stick: VO WILL run FWSEC on the NVIDIA card at this boot."
} else {
    Remove-Item $go -ErrorAction SilentlyContinue
    Write-Host "VO will only report what FWSEC would do (run this with -Fwsec to let it run)."
}
Write-Host "Eject the stick in Windows before pulling it out. On the PC: Secure Boot off, then start from the stick."
