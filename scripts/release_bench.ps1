# The release benchmarks (2026-12-01): ours and NVIDIA's libraries, the same method for all.
#
#   powershell -ExecutionPolicy Bypass -File scripts\release_bench.ps1 [-Sizes 4096,8192,16384] [-Seconds 60] [-Only name,...]
#
# For every size and every kernel: one minute back to back on NVIDIA's driver (GPU events; the
# mean is all launches' operations over their summed time; the median is printed too), with
# nvidia-smi sampling power, SM clock and temperature every 100 ms. No clock lock, no power-limit
# change, no GPU reset, VO's own driver never loaded. Every kernel checks its result before timing.
#
#   golden   GOLDEN FP32 (vi0os cubin ccommander --golden) via tools/ncuhost, golden inputs, 64 words
#            bit for bit against the CPU's FMA chain; at 8192 its whole C is saved for the SHA-256.
#   cublas   cuBLAS SGEMM via tools/cublashost, the same inputs, 64 words within 1e-4 of the exact sum.
#   int24    INT2/4, the master: INT2 values (-2 .. 1) on our INT4 gemm2 (tcgemm --s4 --int2 --stg64),
#            4096 words against the CPU's int32 sums, a second launch equal word for word; C saved.
#   cutlass  CUTLASS v3.5.1 INT4 GEMM on the same INT2 data (tools/cutlasshost), the same checks; C saved.
#   lt8      cuBLASLt INT8 on the same INT2 data (tools/tensorhost --mode int8 --fill int2), 4096 words; C saved.
#
# Logs: logs\release\<size>\<kernel>\ (git-ignored; the text logs are copied to results\raw\release).
param([int[]]$Sizes = @(4096, 8192, 16384), [int]$Seconds = 60, [string[]]$Only = @())
$root = Split-Path -Parent $PSScriptRoot
$exe = @{
    vi0os   = Join-Path $root 'target\release\vi0os.exe'
    ncuhost = Join-Path $root 'tools\ncuhost\target\release\ncuhost.exe'
    cublas  = Join-Path $root 'tools\cublashost\target\release\cublashost.exe'
    tcgemm  = Join-Path $root 'tools\tcprobe\target\release\tcgemm.exe'
    cutlass = Join-Path $root 'tools\cutlasshost\cutlass_int4.exe'
    tensor  = Join-Path $root 'tools\tensorhost\target\release\tensorhost.exe'
}
$best = @('--v','2','--swizzle','--stages','4','--spread','--prefetch','--midbar','--raster','16','--serpentine','--imma-delay','8')
foreach ($n in $Sizes) {
    $runs = [ordered]@{
        golden  = @($exe.ncuhost, (@('--kernels','ccommander','--cubin-args','--golden','--vi0os',$exe.vi0os,'--n',"$n",'--seconds',"$Seconds") + $(if ($n -eq 8192) { @('--save-c','C.f32') } else { @() })))
        cublas  = @($exe.cublas, @('--n',"$n",'--seconds',"$Seconds"))
        int24   = @($exe.tcgemm, ($best + @('--s4','--int2','--stg64','--n',"$n",'--seconds',"$Seconds",'--save-c','C.i32')))
        cutlass = @($exe.cutlass, @('--int2','--n',"$n",'--seconds',"$Seconds",'--save-c','C.i32'))
        lt8     = @($exe.tensor, @('--mode','int8','--fill','int2','--n',"$n",'--seconds',"$Seconds",'--save-c','C.i32'))
    }
    foreach ($name in $runs.Keys) {
        if ($Only.Count -gt 0 -and $Only -notcontains $name) { continue }
        $dir = Join-Path $root "logs\release\$n\$name"; New-Item -ItemType Directory -Force $dir | Out-Null
        $prog, $a = $runs[$name]
        if ($name -eq 'golden') { $a = $a + @('--dir', $dir) }
        $smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv,noheader,nounits','-lms','100' -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $dir 'smi.csv')
        Start-Sleep -Seconds 2
        Push-Location $dir
        $t0 = Get-Date
        $out = & $prog @a 2>&1 | ForEach-Object { "$_" }
        $code = $LASTEXITCODE
        Pop-Location
        Start-Sleep -Seconds 2
        Stop-Process -Id $smi.Id -ErrorAction SilentlyContinue
        $out = @("release_bench: $name n $n, exit $code, started $($t0.ToString('s'))") + $out
        $out | Set-Content (Join-Path $dir 'run.txt')
        $out | Select-String 'release_bench|RIGHT|WRONG|STOPPED|differs|over all|median|failed|error' | ForEach-Object { $_.Line }
        foreach ($f in @('C.f32','C.i32')) {
            $p = Join-Path $dir $f
            if (Test-Path $p) { "$((Get-FileHash $p -Algorithm SHA256).Hash.ToLower())  $f" | Tee-Object -FilePath (Join-Path $dir 'sha256.txt') }
        }
    }
}
