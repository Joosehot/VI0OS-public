# Where the energy goes: the same power meter (power.draw.instant every 50 ms) on kernels that each
# add one consumer: idle; FFMA probe with 1.0; FFMA probe with matmul-like data; replay mode 9 (the
# champion's FFMAs with its LDS.128, no global memory); GOLDEN is logs/energy1. No ncu, no locks.
$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
$dir = '<home>\VI0OS\logs\energy2'; New-Item -ItemType Directory -Force $dir | Out-Null
$sub = Join-Path $dir 'idle'; New-Item -ItemType Directory -Force $sub | Out-Null
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','50' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $sub 'smi.csv')
Start-Sleep -Seconds 8
Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
foreach ($r in @(@('ones2048', 'champion', '--bankprobe 0 --probe-stay --probe-len 2048', 50), @('data2048', 'champion', '--bankprobe 0 --probe-stay --probe-len 2048 --probe-data', 50), @('replay9', 'champion', '--replay --replay-mode 9 --knob 41966064', 300))) {
    Start-Sleep -Seconds 20
    $sub = Join-Path $dir $r[0]; New-Item -ItemType Directory -Force $sub | Out-Null
    $smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','50' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $sub 'smi.csv')
    Start-Sleep -Seconds 2
    $out = & $h --kernels $r[1] --launches $r[3] --vi0os $v --dir $sub --cubin-args $r[2] 2>&1 | ForEach-Object { "$_" }
    Start-Sleep -Seconds 2
    Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
    $out | Set-Content (Join-Path $sub 'ncuhost.txt')
    "$($r[0]): $(($out | Select-String 'RIGHT|WRONG|STOPPED' | Select-Object -First 1).Line)"
    ($out | Select-String 'launch times').Line
}
