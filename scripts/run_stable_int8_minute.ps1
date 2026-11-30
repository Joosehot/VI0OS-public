# The same one-minute test as scripts/run_stable_ones.ps1 for cuBLASLt INT8 (int32 accumulate):
# A and B all 1, 13740 launches back to back (one minute at the 1430-run mean 4.3658 ms), the mean over all of them.
$c = '<home>\VI0OS\tools\tensorhost\target\release\tensorhost.exe'
$dir = '<home>\VI0OS\logs\stable_int8_minute'; New-Item -ItemType Directory -Force $dir | Out-Null
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','100' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $dir 'smi.csv')
Start-Sleep -Seconds 2
$out = & $c --mode int8 --fill ones --launches 13740 2>&1 | ForEach-Object { "$_" }
Start-Sleep -Seconds 2
Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
$out | Set-Content (Join-Path $dir 'tensorhost.txt')
$out
