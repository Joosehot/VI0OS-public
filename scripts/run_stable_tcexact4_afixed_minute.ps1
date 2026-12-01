# As run_stable_tcexact3_minute.ps1 with A fixed (weights): A's remainders made once, before the minute
# nvidia-smi power.draw.instant 100 ms.
$c = '<home>\VI0OS\tools\tcprobe\target\release\tcexact.exe'
$dir = '<home>\VI0OS\logs\stable_tcexact4_afixed_minute'; New-Item -ItemType Directory -Force $dir | Out-Null
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','100' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $dir 'smi.csv')
Start-Sleep -Seconds 2
$out = & $c --timed --wide --oneshot --r8 --bt-shared --a-fixed --seconds 60 2>&1 | ForEach-Object { "$_" }
Start-Sleep -Seconds 2
Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
$out | Set-Content (Join-Path $dir 'tcexact.txt')
$out
