# Builds the VI0OS kernel and boots it in QEMU with UEFI firmware. It starts into the VO shell.
# Usage: powershell -File scripts/qemu.ps1 [-Seconds 8] [-Window]
#   default: headless; serial goes to logs/serial.log, a screenshot to logs/screen.ppm
#   -Window: opens QEMU's window, where the shell takes the keyboard (this terminal is its
#            serial line); it runs until `shutdown` or until the window is closed
# tools/qemu_test.py tests the shell: it types on the emulated keyboard.
param([int]$Seconds = 8, [switch]$Window)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$qemuDir = 'C:\Program Files\qemu'
$qemu = Join-Path $qemuDir 'qemu-system-x86_64.exe'
$firmware = Join-Path $qemuDir 'share\edk2-x86_64-code.fd'

Push-Location (Join-Path $root 'kernel')
cargo build --release
if ($LASTEXITCODE -ne 0) { Pop-Location; exit 1 }
Pop-Location

$logs = Join-Path $root 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
# The boot disk is a FAT image: the kernel writes its boot report there (\VO\REPORT.TXT).
$disk = Join-Path $logs 'boot.img'
python (Join-Path $root 'tools\fatimg.py') make $disk ((Join-Path $root 'kernel\target\x86_64-unknown-uefi\release\vi0os-kernel.efi') + '=EFI/BOOT/BOOTX64.EFI')
if ($LASTEXITCODE -ne 0) { exit 1 }
$serial = Join-Path $logs 'serial.log'
Remove-Item $serial -ErrorAction SilentlyContinue

$common = @('-machine', 'q35', '-m', '512M', '-no-reboot',
    '-drive', "if=pflash,format=raw,readonly=on,file=$firmware",
    '-drive', "format=raw,file=$disk")
if ($Window) {
    & $qemu @common -serial stdio
    exit $LASTEXITCODE
}
$argv = ($common + @('-display', 'none', '-serial', "file:$serial", '-qmp', 'tcp:127.0.0.1:4445,server,nowait')) |
    ForEach-Object { if ($_ -match ' ') { "`"$_`"" } else { $_ } }
$p = Start-Process -FilePath $qemu -PassThru -NoNewWindow -ArgumentList ($argv -join ' ')
Start-Sleep -Seconds $Seconds
try {
    $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 4445)
    $s = $c.GetStream(); $w = New-Object System.IO.StreamWriter($s); $w.AutoFlush = $true
    $r = New-Object System.IO.StreamReader($s)
    $null = $r.ReadLine()
    $shot = (Join-Path $logs 'screen.ppm').Replace('\', '/')
    foreach ($cmd in '{"execute":"qmp_capabilities"}', "{`"execute`":`"screendump`",`"arguments`":{`"filename`":`"$shot`"}}", '{"execute":"quit"}') {
        $w.WriteLine($cmd); Start-Sleep -Milliseconds 400
    }
    $c.Close()
} catch { Write-Warning "QMP: $_" }
Start-Sleep -Milliseconds 500
if (-not $p.HasExited) { $p.Kill() }
Write-Host "---- serial ($serial)"
Get-Content $serial -ErrorAction SilentlyContinue
