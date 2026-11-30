# Joules a matmul: GOLDEN and the champion before it (41966064), 300 launches each back to back
# (about 17 s), nvidia-smi power.draw.instant every 50 ms. No ncu, no clock lock, no power limit.
$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
$dir = '<home>\VI0OS\logs\energy1'; New-Item -ItemType Directory -Force $dir | Out-Null
foreach ($r in @(@('golden', '--golden'), @('champ41966064', '--shape 128x256x16 --thread 8x16 --knob 41966064'))) {
    $sub = Join-Path $dir $r[0]; New-Item -ItemType Directory -Force $sub | Out-Null
    $csv = Join-Path $sub 'smi.csv'
    $smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','50' -NoNewWindow -PassThru -RedirectStandardOutput $csv
    Start-Sleep -Seconds 2
    $out = & $h --kernels ccommander --launches 300 --vi0os $v --dir $sub --cubin-args $r[1] 2>&1 | ForEach-Object { "$_" }
    Start-Sleep -Seconds 2
    Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
    $out | Set-Content (Join-Path $sub 'ncuhost.txt')
    "$($r[0]): $(($out | Select-String 'RIGHT|WRONG|STOPPED' | Select-Object -First 1).Line)"
    ($out | Select-String 'launch times').Line
    Start-Sleep -Seconds 20
}
