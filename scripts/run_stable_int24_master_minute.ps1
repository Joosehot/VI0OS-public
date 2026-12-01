# The Tensor Core master INT2/4 + STG.E.64 (tcgemm --v 2 ... --s4 --int2 --stg64), one minute back to
# back at 8192^3 on INT2 data (the master's own measure); nvidia-smi power.draw.instant every 100 ms.
$root = Split-Path -Parent $PSScriptRoot
$c = Join-Path $root 'tools\tcprobe\target\release\tcgemm.exe'
$dir = Join-Path $root 'logs\stable_int24_master_minute'; New-Item -ItemType Directory -Force $dir | Out-Null
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','100' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $dir 'smi.csv')
Start-Sleep -Seconds 2
$a = @('--v','2','--swizzle','--stages','4','--spread','--prefetch','--midbar','--raster','16','--serpentine','--imma-delay','8','--s4','--int2','--stg64','--seconds','60')
$out = & $c @a 2>&1 | ForEach-Object { "$_" }
Start-Sleep -Seconds 2
Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
$out | Set-Content (Join-Path $dir 'tcgemm.txt')
$out | Select-String -NotMatch 'version'
