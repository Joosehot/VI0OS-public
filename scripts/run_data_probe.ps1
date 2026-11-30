$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
$dir = '<home>\VI0OS\logs\fix28'; New-Item -ItemType Directory -Force $dir | Out-Null
$probes = @(@('ones2048', '--bankprobe 0 --probe-stay --probe-len 2048'), @('data2048', '--bankprobe 0 --probe-stay --probe-len 2048 --probe-data'))
$pok = @()
foreach ($r in $probes) {
    $sub = Join-Path $dir $r[0]; New-Item -ItemType Directory -Force $sub | Out-Null
    # The check, then 30 launches with nvidia-smi sampling every 100 ms (power, clock, temperature).
    $csv = Join-Path $sub 'smi.csv'
    $smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv','-lms','100' -NoNewWindow -PassThru -RedirectStandardOutput $csv
    Start-Sleep -Seconds 1
    $out = & $h --kernels champion --launches 30 --vi0os $v --dir $sub --cubin-args $r[1] 2>&1 | ForEach-Object { "$_" }
    Start-Sleep -Seconds 1
    Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
    $right = ($out | Select-String 'RIGHT, 64').Count -gt 0
    "$($r[0]) [$($r[1])]: $(if ($right) { 'RIGHT' } else { 'NOT RIGHT: ' + (($out | Select-Object -Last 2) -join ' ') })"
    ($out | Select-String 'launch times') | ForEach-Object { "  " + $_.Line }
    if ($right) { $pok += ,$r }
}
if ($pok.Count -eq 0) { 'nothing clean, ncu not run'; exit 1 }
$ps = ($pok | ForEach-Object { "$($_[0])=$($_[1])" }) -join ';'
$p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList '-ExecutionPolicy','Bypass','-File','<home>\VI0OS\scripts\probes2_admin.ps1','-Variants','""','-Probes',"`"$ps`""
"ncu exit $($p.ExitCode)"
Get-ChildItem <home>\VI0OS\logs\ncu -Directory -Filter 'probe-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | ForEach-Object { $_.FullName }
