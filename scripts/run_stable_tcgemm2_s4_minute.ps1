# INT4 gemm2 (tcgemm --v 2 --s4, IMMA.16864.S4.S4, the best gemm2's fixes), one minute back to back;
# -Int2 uses INT2 values (-2 .. 1) as the data. nvidia-smi power.draw.instant 100 ms.
param([switch]$Int2)
$c = '<home>\VI0OS\tools\tcprobe\target\release\tcgemm.exe'
$tag = if ($Int2) { 'int2' } else { 'int4' }
$dir = "<home>\VI0OS\logs\stable_tcgemm2_s4_${tag}_minute"; New-Item -ItemType Directory -Force $dir | Out-Null
$smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','100' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $dir 'smi.csv')
Start-Sleep -Seconds 2
$a = @('--v','2','--swizzle','--stages','4','--spread','--prefetch','--midbar','--raster','16','--serpentine','--imma-delay','8','--s4','--seconds','60')
if ($Int2) { $a += '--int2' }
$out = & $c @a 2>&1 | ForEach-Object { "$_" }
Start-Sleep -Seconds 2
Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
$out | Set-Content (Join-Path $dir 'tcgemm.txt')
$out
