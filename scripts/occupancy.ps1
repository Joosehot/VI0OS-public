# occupancy: the CCommander at 8, 12 and 16 warps an SM, and the champion, on NVIDIA's own driver.
# For each kernel, first at the card's own clock and then with the clock locked at 2200 MHz
# (nvidia-smi -lgc 2200,2200; reset with -rgc at the end, also after an error):
#   1. ncu --set full (--clock-control none): registers, achieved occupancy, issue slots, stalls,
#      duration, SM frequency. ncuhost checks the kernel against the processor first; a wrong one
#      STOPS the run.
#   2. a sustained run: ncuhost, 300 launches more, no ncu, with nvidia-smi sampling power, clock,
#      temperature and clock event reasons every 100 ms.
# Variants (vi0os cubin ccommander --warps N): 8 = the CCommander as it is; 12 = tile 8 x 8, 8 x 16
# threads (block tile 128 x 64), two fragment sets; 16 = tile 8 x 4, 32 x 16 threads (block tile
# 128 x 128), two fragment sets.
#
# Before this: the card enabled on NVIDIA's driver, VO's driver (vogpu) not loaded. As administrator:
#
#   powershell -ExecutionPolicy Bypass -File scripts/occupancy.ps1
#
# Everything goes to logs/ncu/occ-<time>/. It never touches VO's driver and never resets the card.
# Other kernels: -Variants "tag=cubin args;tag=cubin args" (default the three below), -Clocks
# "own" or "own,2200" (default both), -NoChampion. Example, fix 12 alone at the card's own clock:
#   scripts/occupancy.ps1 -Variants "ccommander-unroll=--unroll" -Clocks own -NoChampion
# -Launches N: the sustained run's launches (default 300).
param([string]$Kernel = 'ccommander', [string]$Variants = 'ccommander-w8=--warps 8;ccommander-w12=--warps 12;ccommander-w16=--warps 16', [string]$Clocks = 'own,2200', [switch]$NoChampion, [int]$Launches = 300)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'occupancy: run this as administrator.'; exit 2 }
$vo = Get-Service vogpu -ErrorAction SilentlyContinue
if ($vo -and $vo.Status -ne 'Stopped') { Write-Host 'occupancy: VO''s driver (vogpu) is loaded; power the machine off and on first.'; exit 2 }
$card = Get-PnpDevice -Class Display -PresentOnly | Where-Object { $_.InstanceId -match 'VEN_10DE&DEV_2786' }
if (-not $card -or $card.Status -ne 'OK') { Write-Host 'occupancy: the RTX 4070 is not on NVIDIA''s driver.'; exit 2 }
$ncu = (Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Compute *\ncu.bat' | Sort-Object FullName | Select-Object -Last 1).FullName
$host_exe = Join-Path $root 'tools\ncuhost\target\release\ncuhost.exe'
$vi0os = Join-Path $root 'target\release\vi0os.exe'
$dir = Join-Path $root ("logs\ncu\occ-{0}" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Force $dir | Out-Null
$txt = Join-Path $dir 'occupancy.txt'
function Say($s) { Add-Content -Path $txt -Value $s -Encoding utf8; Write-Host $s }
Say ("occupancy: kernels = $Variants" + $(if ($NoChampion) { '' } else { ' and the champion (fmaloop)' }) + ", clocks $Clocks, commit = " + (& git -C $root log -1 --format='%h %s'))
$ErrorActionPreference = 'Continue'

function Run-One($tag, $kernel, $cargs) {
    $rep = Join-Path $dir "$tag"
    # 'cubin args ++ host args': what follows ' ++ ' goes to ncuhost itself (e.g. --l2-setaside max).
    $xargs = ''
    if ($cargs -and $cargs.Contains(' ++ ')) { $parts = $cargs -split ' \+\+ ', 2; $cargs = $parts[0]; $xargs = ' ' + $parts[1] }
    $hargs = "--kernels $kernel --launches 1 --vi0os `"$vi0os`"$xargs"
    if ($cargs) { $hargs += " --cubin-args `"$cargs`"" }
    $name = if ($kernel -eq 'champion') { 'champion' } else { 'ccommander' }
    $argv = "--set full --clock-control none --kernel-id `"::regex:^($name)`$:2`" -f -o `"$rep`" `"$host_exe`" $hargs"
    Say "occupancy: $tag ncu $argv"
    $p = Start-Process -FilePath $ncu -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$rep-ncu.txt" -RedirectStandardError "$rep-ncu-stderr.txt"
    Get-Content "$rep-ncu.txt", "$rep-ncu-stderr.txt" | Select-String 'RIGHT|WRONG|STOPPED|ERROR|Report' | ForEach-Object { Say $_.Line }
    if ($p.ExitCode -ne 0) { Say "occupancy: $tag ncu exit code $($p.ExitCode)"; return $false }
    Start-Process -FilePath $ncu -ArgumentList "-i `"$rep.ncu-rep`" --page details" -NoNewWindow -Wait -RedirectStandardOutput "$rep-details.txt" -RedirectStandardError "$rep-details-stderr.txt" | Out-Null
    Start-Process -FilePath $ncu -ArgumentList "-i `"$rep.ncu-rep`" --page raw --csv" -NoNewWindow -Wait -RedirectStandardOutput "$rep-raw.csv" -RedirectStandardError "$rep-raw-stderr.txt" | Out-Null
    # The sustained run, $Launches launches (default 300), with nvidia-smi.
    $csv = "$rep-smi.csv"
    $smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,power.draw,power.draw.instant,clocks.sm,temperature.gpu,clocks_throttle_reasons.active','--format=csv','-lms','100' -NoNewWindow -PassThru -RedirectStandardOutput $csv
    Start-Sleep -Seconds 1
    $hargs2 = "--kernels $kernel --launches $Launches --vi0os `"$vi0os`"$xargs"
    if ($cargs) { $hargs2 += " --cubin-args `"$cargs`"" }
    $q = Start-Process -FilePath $host_exe -ArgumentList $hargs2 -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$rep-sustained.txt" -RedirectStandardError "$rep-sustained-stderr.txt"
    Start-Sleep -Seconds 1
    Stop-Process -Id $smi.Id -Force
    Get-Content "$rep-sustained.txt", "$rep-sustained-stderr.txt" | Select-String 'RIGHT|WRONG|STOPPED|launch\(es\) done|median' | ForEach-Object { Say $_.Line }
    return ($q.ExitCode -eq 0)
}

$ok = $true
try {
    foreach ($clock in ($Clocks -split ',')) {
        if ($clock -eq '2200') {
            Say 'occupancy: nvidia-smi -lgc 2200,2200'
            & nvidia-smi -lgc 2200,2200 2>&1 | ForEach-Object { Say "$_" }
        }
        foreach ($v in ($Variants -split ';')) {
            $tag, $cargs = $v -split '=', 2
            if (-not (Run-One "$tag-$clock" $Kernel $cargs)) { $ok = $false; break }
        }
        if (-not $ok) { break }
        if (-not $NoChampion) {
            if (-not (Run-One "champion-$clock" 'champion' '')) { $ok = $false; break }
        }
    }
} finally {
    Say 'occupancy: nvidia-smi -rgc'
    & nvidia-smi -rgc 2>&1 | ForEach-Object { Say "$_" }
}
Say "occupancy: done, all ran: $ok; the logs: $dir"
if ($ok) { exit 0 } else { exit 1 }
