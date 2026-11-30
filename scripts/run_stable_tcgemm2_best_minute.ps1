# T5 fix 20: the best gemm2 (tools/tcprobe tcgemm --v 2 + the kept fixes), one minute back to back, one modulus;
# nvidia-smi power.draw.instant 100 ms.
$c = '<home>\VI0OS\tools\tcprobe\target\release\tcgemm.exe'
$dir = '<home>\VI0OS\logs\stable_tcgemm2_best_minute'; New-Item -ItemType Directory -Force $dir | Out-Null
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','100' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $dir 'smi.csv')
Start-Sleep -Seconds 2
$out = & $c --v 2 --swizzle --stages 4 --spread --prefetch --midbar --raster 16 --serpentine --imma-delay 8 --seconds 60 2>&1 | ForEach-Object { "$_" }
Start-Sleep -Seconds 2
Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
$out | Set-Content (Join-Path $dir 'tcgemm.txt')
$out
