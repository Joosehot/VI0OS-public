# cclong step 1: knob 512 (reuse over the shared loads) on the champion 41966064 = 41966576.
$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
$dir = '<home>\VI0OS\logs\fix29'; New-Item -ItemType Directory -Force $dir | Out-Null
$cargs = '--long --shape 128x256x16 --thread 8x16 --knob 41966576'
$out = & $h --kernels ccommander --launches 0 --vi0os $v --dir $dir --cubin-args $cargs --repeat-check 5 2>&1 | ForEach-Object { "$_" }
$out | Select-String 'kernel =|RIGHT|WRONG|repeat check:|STOPPED' | ForEach-Object { $_.Line.Substring(0, [Math]::Min(160, $_.Line.Length)) }
$right = ($out | Select-String 'RIGHT, 64').Count -gt 0
$clean = ($out | Select-String 'repeat check: 0 differing').Count -gt 0
if (-not ($right -and $clean)) { 'not clean: ncu not run'; exit 1 }
$vs = "long41966576=$cargs"
$ps = 'replay0=--replay --replay-mode 0 --knob 41966064;replay4=--replay --replay-mode 4 --knob 41966064'
$p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList '-ExecutionPolicy','Bypass','-File','<home>\VI0OS\scripts\probes2_admin.ps1','-Variants',"`"$vs`"",'-Probes',"`"$ps`""
"admin exit $($p.ExitCode)"
