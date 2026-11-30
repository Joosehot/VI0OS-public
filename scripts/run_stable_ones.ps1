# One minute back to back: GOLDEN with A and B all 1.0 (--fill ones), 1430 launches (about 42 ms
# each), the mean TFLOPS over all of them; nvidia-smi power.draw.instant every 100 ms.
$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
$dir = '<home>\VI0OS\logs\stable_ones'; New-Item -ItemType Directory -Force $dir | Out-Null
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','100' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $dir 'smi.csv')
Start-Sleep -Seconds 2
$out = & $h --kernels ccommander --launches 1430 --vi0os $v --dir $dir --cubin-args '--golden' --fill ones 2>&1 | ForEach-Object { "$_" }
Start-Sleep -Seconds 2
Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
$out | Set-Content (Join-Path $dir 'ncuhost.txt')
$out | Select-String 'fill ones|RIGHT|WRONG|STOPPED|launch times|all 1430'
