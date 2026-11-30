# The data probe through the standard ncu path (occupancy.ps1: driver checks, ncu --set full at the
# card's own clock, Duration from the details page, then 30 launches with nvidia-smi).
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
$vs = 'ones2048=--bankprobe 0 --probe-stay --probe-len 2048;data2048=--bankprobe 0 --probe-stay --probe-len 2048 --probe-data'
$cmd = "& '<home>\VI0OS\scripts\occupancy.ps1' -Kernel champion -Variants '$vs' -Clocks own -NoChampion -Launches 30"
$p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList '-ExecutionPolicy','Bypass','-Command',"`"$cmd`""
"exit $($p.ExitCode)"
Get-ChildItem <home>\VI0OS\logs\ncu -Directory -Filter 'occ-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | ForEach-Object { $_.FullName }
