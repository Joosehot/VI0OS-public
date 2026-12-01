param([string]$Tag = 'tcgemm', [string]$HostArgs = '')
# Nsight Compute, one launch at the card's own clock, for T4 tcgemm1 (tools/tcprobe), on the
# golden inputs (as GOLDEN's ncu run). The measured launch is alone between cudaProfilerStart/Stop,
# so ncu --profile-from-start off profiles every kernel of that one call. Run as administrator.
$root = '<home>\VI0OS'
$ncu = (Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Compute *\ncu.bat' | Sort-Object FullName | Select-Object -Last 1).FullName
$exe = "$root\tools\tcprobe\target\release\tcexact.exe"
$gold = '<home>\Nuome\bench\ffma_loop\golden_c_8192.f32'
$dir = Join-Path $root ("logs\ncu\{1}-{0}" -f (Get-Date -Format 'yyyyMMdd-HHmmss'), $Tag); New-Item -ItemType Directory -Force $dir | Out-Null
$rep = Join-Path $dir $Tag
$argv = "--set full --clock-control none --profile-from-start off -f -o `"$rep`" `"$exe`" $HostArgs"
"$Tag : ncu $argv" | Set-Content (Join-Path $dir 'run.txt')
$p = Start-Process -FilePath $ncu -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$rep-ncu.txt" -RedirectStandardError "$rep-ncu-stderr.txt"
"ncu exit $($p.ExitCode)" | Add-Content (Join-Path $dir 'run.txt')
Start-Process -FilePath $ncu -ArgumentList "-i `"$rep.ncu-rep`" --page details" -NoNewWindow -Wait -RedirectStandardOutput "$rep-details.txt" -RedirectStandardError "$rep-details-stderr.txt" | Out-Null
Start-Process -FilePath $ncu -ArgumentList "-i `"$rep.ncu-rep`" --page raw --csv" -NoNewWindow -Wait -RedirectStandardOutput "$rep-raw.csv" -RedirectStandardError "$rep-raw-stderr.txt" | Out-Null
$dir | Set-Content (Join-Path $root 'logs\ncu\tcgemm-last.txt')
