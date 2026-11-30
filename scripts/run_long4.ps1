# cclong 50035703: the champion 41966064 + 1 + 2 + 4 + 512 + 8192 + 65536 + 131072 + 524288 + 1048576 + 2097152 + 4194304.
$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
$dir = '<home>\VI0OS\logs\fix32'; New-Item -ItemType Directory -Force $dir | Out-Null
$cargs = '--long --shape 128x256x16 --thread 8x16 --knob 50035703'
$out = & $h --kernels ccommander --launches 0 --vi0os $v --dir $dir --cubin-args $cargs --repeat-check 5 2>&1 | ForEach-Object { "$_" }
$out | Select-String 'knob|RIGHT|WRONG|repeat check:|STOPPED' | ForEach-Object { $_.Line.Substring(0, [Math]::Min(160, $_.Line.Length)) }
if (-not (($out | Select-String 'RIGHT, 64').Count -gt 0 -and ($out | Select-String 'repeat check: 0 differing').Count -gt 0)) { 'not clean: ncu not run'; exit 1 }
$cmd = "& '<home>\VI0OS\scripts\occupancy.ps1' -Kernel ccommander -Variants 'long50035703=$cargs' -Clocks own -NoChampion -Launches 30"
$p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList '-ExecutionPolicy','Bypass','-Command',"`"$cmd`""
"admin exit $($p.ExitCode)"
