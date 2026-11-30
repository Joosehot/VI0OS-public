# One minute back to back of the exact 8-remainder product (tools/tensorhost --mode exact8), the whole
# way from FP32 A, B to FP32 C, on the golden inputs; nvidia-smi power.draw.instant 100 ms.
$c = '<home>\VI0OS\tools\tensorhost\target\release\tensorhost.exe'
$dir = '<home>\VI0OS\logs\stable_exact8_minute'; New-Item -ItemType Directory -Force $dir | Out-Null
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','100' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $dir 'smi.csv')
Start-Sleep -Seconds 2
$out = & $c --mode exact8 --golden-c '<home>\Nuome\bench\ffma_loop\golden_c_8192.f32' --seconds 60 2>&1 | ForEach-Object { "$_" }
Start-Sleep -Seconds 2
Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
$out | Set-Content (Join-Path $dir 'tensorhost.txt')
$out
