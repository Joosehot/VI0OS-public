# Splitting "the rest" (6.90 pJ a FFMA): GOLDEN with A and B all 1.0 (--fill ones: the data's
# toggling everywhere), and GOLDEN at raster 16 (DRAM 7.26 GB against 4.96, the cycles the same:
# the DRAM's cost a GB). Same meter as energy1 / energy2: 300 launches, power.draw.instant 50 ms.
$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
$dir = '<home>\VI0OS\logs\energy3'; New-Item -ItemType Directory -Force $dir | Out-Null
foreach ($r in @(@('golden_ones', '--golden', '--fill ones'), @('golden_r16', '--shape 128x256x16 --thread 8x16 --raster 16 --knob 109206512', ''))) {
    Start-Sleep -Seconds 20
    $sub = Join-Path $dir $r[0]; New-Item -ItemType Directory -Force $sub | Out-Null
    $smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','50' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $sub 'smi.csv')
    Start-Sleep -Seconds 2
    $args2 = @('--kernels', 'ccommander', '--launches', '300', '--vi0os', $v, '--dir', $sub, '--cubin-args', $r[1])
    if ($r[2]) { $args2 += $r[2].Split(' ') }
    $out = & $h @args2 2>&1 | ForEach-Object { "$_" }
    Start-Sleep -Seconds 2
    Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
    $out | Set-Content (Join-Path $sub 'ncuhost.txt')
    "$($r[0]): $(($out | Select-String 'fill ones|RIGHT|WRONG|STOPPED') -join ' | ')"
    ($out | Select-String 'launch times').Line
}
