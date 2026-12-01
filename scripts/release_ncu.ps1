# The release's Nsight Compute runs (2026-12-01): one call of each kernel at each size, at the card's
# own clock (--clock-control none: no clock lock), on NVIDIA's driver; the champion's measure (rule 9).
#
#   powershell -ExecutionPolicy Bypass -File scripts\release_ncu.ps1 [-Sizes 4096,8192,16384] [-Only name,...]
#
# The same kernels and inputs as scripts/release_bench.ps1. GOLDEN: ncuhost's launch 2 (the first
# after the checking launch); the others: the measured call between cudaProfilerStart/Stop
# (--profile-from-start off), every kernel in it. The reports (.ncu-rep) stay in logs\release-ncu
# (git-ignored: they hold the machine's names and NVIDIA's SASS); only tools/ncurelease.py's line of
# metrics goes to summary.txt.
param([int[]]$Sizes = @(4096, 8192, 16384), [string[]]$Only = @())
$root = Split-Path -Parent $PSScriptRoot
$ncu = (Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Compute *\ncu.bat' | Sort-Object FullName | Select-Object -Last 1).FullName
$vi0os = Join-Path $root 'target\release\vi0os.exe'
$best = '--v 2 --swizzle --stages 4 --spread --prefetch --midbar --raster 16 --serpentine --imma-delay 8'
$out = Join-Path $root 'logs\release-ncu'; New-Item -ItemType Directory -Force $out | Out-Null
$summary = Join-Path $out 'summary.txt'
foreach ($n in $Sizes) {
    $runs = [ordered]@{
        golden  = @((Join-Path $root 'tools\ncuhost\target\release\ncuhost.exe'), "--kernels ccommander --cubin-args --golden --vi0os `"$vi0os`" --n $n --launches 1 --dir `"$out\cubin-$n`"", '--kernel-id "::regex:^ccommander$:2"', 'fp')
        cublas  = @((Join-Path $root 'tools\cublashost\target\release\cublashost.exe'), "--n $n", '--profile-from-start off', 'fp')
        int24   = @((Join-Path $root 'tools\tcprobe\target\release\tcgemm.exe'), "$best --s4 --int2 --stg64 --n $n", '--profile-from-start off', 'int')
        cutlass = @((Join-Path $root 'tools\cutlasshost\cutlass_int4.exe'), "--int2 --n $n", '--profile-from-start off', 'int')
        lt8     = @((Join-Path $root 'tools\tensorhost\target\release\tensorhost.exe'), "--mode int8 --fill int2 --n $n", '--profile-from-start off', 'int')
    }
    foreach ($name in $runs.Keys) {
        if ($Only.Count -gt 0 -and $Only -notcontains $name) { continue }
        $exe, $hargs, $pick, $kind = $runs[$name]
        $rep = Join-Path $out "$name-$n"
        $argv = "--set full --clock-control none $pick -f -o `"$rep`" `"$exe`" $hargs"
        $p = Start-Process -FilePath $ncu -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$rep-ncu.txt" -RedirectStandardError "$rep-ncu-stderr.txt"
        Start-Process -FilePath $ncu -ArgumentList "-i `"$rep.ncu-rep`" --page raw --csv" -NoNewWindow -Wait -RedirectStandardOutput "$rep-raw.csv" -RedirectStandardError "$rep-raw-stderr.txt" | Out-Null
        $check = (Get-Content "$rep-ncu.txt" | Select-String 'RIGHT|WRONG|STOPPED' | Select-Object -First 1).Line
        $line = & python (Join-Path $root 'tools\ncurelease.py') "$rep-raw.csv" $n $kind 2>&1
        $row = "{0,-8} {1,6}  ncu exit {2}; {3}; {4}" -f $name, $n, $p.ExitCode, $check, $line
        $row | Add-Content $summary
        $row
    }
}
