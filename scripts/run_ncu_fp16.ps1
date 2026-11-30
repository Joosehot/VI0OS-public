# Nsight Compute, one launch at the card's own clock, for cuBLAS FP16 (FP32 accumulate) (tools/tensorhost), on the
# golden inputs (as GOLDEN's ncu run). The measured launch is alone between cudaProfilerStart/Stop,
# so ncu --profile-from-start off profiles every kernel of that one call. Run as administrator.
$root = '<home>\VI0OS'
$ncu = (Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Compute *\ncu.bat' | Sort-Object FullName | Select-Object -Last 1).FullName
$exe = "$root\tools\tensorhost\target\release\tensorhost.exe"
$gold = '<home>\Nuome\bench\ffma_loop\golden_c_8192.f32'
$dir = Join-Path $root ("logs\ncu\fp16-{0}" -f (Get-Date -Format 'yyyyMMdd-HHmmss')); New-Item -ItemType Directory -Force $dir | Out-Null
$rep = Join-Path $dir 'fp16'
$argv = "--set full --clock-control none --profile-from-start off -f -o `"$rep`" `"$exe`" --mode fp16 --golden-c `"$gold`""
"fp16: ncu $argv" | Set-Content (Join-Path $dir 'run.txt')
$p = Start-Process -FilePath $ncu -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$rep-ncu.txt" -RedirectStandardError "$rep-ncu-stderr.txt"
"ncu exit $($p.ExitCode)" | Add-Content (Join-Path $dir 'run.txt')
Start-Process -FilePath $ncu -ArgumentList "-i `"$rep.ncu-rep`" --page details" -NoNewWindow -Wait -RedirectStandardOutput "$rep-details.txt" -RedirectStandardError "$rep-details-stderr.txt" | Out-Null
Start-Process -FilePath $ncu -ArgumentList "-i `"$rep.ncu-rep`" --page raw --csv" -NoNewWindow -Wait -RedirectStandardOutput "$rep-raw.csv" -RedirectStandardError "$rep-raw-stderr.txt" | Out-Null
$dir | Set-Content (Join-Path $root 'logs\ncu\fp16-last.txt')
