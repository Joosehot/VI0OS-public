param([string]$Variants, [string]$Probes)
# As administrator: the matmul variants through occupancy.ps1, then each probe ("tag=cubin args") through ncu.
$root = '<home>\VI0OS'
if ($Variants) { & "$root\scripts\occupancy.ps1" -Variants $Variants -Clocks own -NoChampion -Launches 30 }
$ncu = (Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Compute *\ncu.bat' | Sort-Object FullName | Select-Object -Last 1).FullName
$h = "$root\tools\ncuhost\target\release\ncuhost.exe"; $v = "$root\target\release\vi0os.exe"
$dir = Join-Path $root ("logs\ncu\probe-{0}" -f (Get-Date -Format 'yyyyMMdd-HHmmss')); New-Item -ItemType Directory -Force $dir | Out-Null
foreach ($pr in ($Probes -split ';')) {
    $tag, $cargs = $pr -split '=', 2
    $rep = Join-Path $dir $tag
    $argv = "--set full --clock-control none --kernel-id `"::regex:^(champion)`$:2`" -f -o `"$rep`" `"$h`" --kernels champion --launches 1 --vi0os `"$v`" --cubin-args `"$cargs`""
    $p = Start-Process -FilePath $ncu -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$rep-ncu.txt" -RedirectStandardError "$rep-ncu-stderr.txt"
    "$tag [$cargs] ncu exit $($p.ExitCode)" | Out-File (Join-Path $dir 'run.txt') -Append -Encoding utf8
    Start-Process -FilePath $ncu -ArgumentList "-i `"$rep.ncu-rep`" --page raw --csv" -NoNewWindow -Wait -RedirectStandardOutput "$rep-raw.csv" -RedirectStandardError "$rep-raw-stderr.txt" | Out-Null
}
