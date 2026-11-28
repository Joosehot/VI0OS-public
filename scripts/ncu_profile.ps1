# ncu_profile: Nsight Compute on VO's own kernels, through NVIDIA's OWN driver (not VO's).
# tools/ncuhost packs each kernel as a cubin (vi0os cubin), loads it with cuModuleLoad, checks it
# against the processor (a wrong one STOPS the run) and launches it once more; ncu --set full
# profiles that second launch of each. Kernels: sniper (run 55's Sniper Gun), ccommander, champion.
#
# Before this, by hand (docs/NSIGHT.md):
#   1. power the machine off and on (VO's driver, vogpu, is not loaded after a start; never unload it under a running card);
#   2. enable the RTX 4070 in Device Manager (it is disabled so that VO can own it);
#   3. run this as administrator:
#
#   powershell -ExecutionPolicy Bypass -File scripts/ncu_profile.ps1 [-Kernels sniper,ccommander,champion] [-Clock]
#
# -Clock: the card's own clock (--clock-control none, not ncu's locked base clock) and only the
# Speed of Light section (duration, SM frequency, throughputs), so a few replay passes, not 38.
#
# The report: logs/ncu/ncu-<time>.ncu-rep (open in Nsight Compute), its details as text next to it,
# and this run's output in logs/ncu/ncu-<time>.txt. It never touches VO's driver and never resets the card.
param([string]$Kernels = 'sniper,ccommander,champion', [switch]$Clock, [switch]$FullFree, [string]$CubinArgs = '', [string]$HostArgs = '')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { Write-Host 'ncu_profile: run this as administrator (ncu needs it for the counters).'; exit 2 }

$vo = Get-Service vogpu -ErrorAction SilentlyContinue
if ($vo -and $vo.Status -ne 'Stopped') { Write-Host 'ncu_profile: VO''s driver (vogpu) is loaded. Power the machine off and on first; do not unload it by hand.'; exit 2 }
$card = Get-PnpDevice -Class Display -PresentOnly | Where-Object { $_.InstanceId -match 'VEN_10DE&DEV_2786' }
if (-not $card -or $card.Status -ne 'OK') { Write-Host "ncu_profile: the RTX 4070 is not running on NVIDIA's driver (status: $($card.Status)). Enable it in Device Manager first."; exit 2 }

$ncu = Get-ChildItem 'C:\Program Files\NVIDIA Corporation\Nsight Compute *\ncu.bat' | Sort-Object FullName | Select-Object -Last 1
if (-not $ncu) { Write-Host 'ncu_profile: Nsight Compute is not installed.'; exit 2 }
$host_exe = Join-Path $root 'tools\ncuhost\target\release\ncuhost.exe'
$vi0os = Join-Path $root 'target\release\vi0os.exe'
foreach ($f in @($host_exe, $vi0os)) { if (-not (Test-Path $f)) { Write-Host "ncu_profile: $f is not built."; exit 2 } }

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$dir = Join-Path $root 'logs\ncu'
New-Item -ItemType Directory -Force $dir | Out-Null
$rep = Join-Path $dir "ncu-$stamp"
$txt = "$rep.txt"
$names = ($Kernels -split ',' | ForEach-Object { @{ sniper = 'sniper_gun'; ccommander = 'ccommander'; champion = 'champion' }[$_] }) -join '|'

"ncu_profile: kernels = $Kernels (cubin names $names), commit = " + (& git -C $root log -1 --format='%h %s') | Tee-Object -FilePath $txt
"ncu_profile: $($ncu.FullName)" | Tee-Object -FilePath $txt -Append
# ncu writes to stderr; in Windows PowerShell 5.1 that is an error under 'Stop', so it runs as a
# process of its own with its output in files.
$out = "$rep-ncu.txt"
$err = "$rep-ncu-stderr.txt"
# -FullFree: --set full at the card's own clock. -CubinArgs: for vi0os cubin (e.g. "--warps 4");
# -HostArgs: for ncuhost (e.g. "--carveout 32").
$what = if ($Clock) { '--clock-control none --section SpeedOfLight' } elseif ($FullFree) { '--set full --clock-control none' } else { '--set full' }
$more = $HostArgs
if ($CubinArgs) { $more += " --cubin-args `"$CubinArgs`"" }
$argv = "$what --kernel-id `"::regex:^($names)`$:2`" -f -o `"$rep`" `"$host_exe`" --kernels $Kernels --launches 1 --vi0os `"$vi0os`" $more"
"ncu_profile: ncu $argv" | Tee-Object -FilePath $txt -Append
$p = Start-Process -FilePath $ncu.FullName -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
$code = $p.ExitCode
Get-Content $out, $err | Tee-Object -FilePath $txt -Append
if (Test-Path "$rep.ncu-rep") {
    Start-Process -FilePath $ncu.FullName -ArgumentList "-i `"$rep.ncu-rep`" --page details" -NoNewWindow -Wait -RedirectStandardOutput "$rep-details.txt" -RedirectStandardError "$rep-details-stderr.txt" | Out-Null
    "ncu_profile: exit code $code; report $rep.ncu-rep, details $rep-details.txt, log $txt" | Tee-Object -FilePath $txt -Append
} else {
    "ncu_profile: exit code $code; no report written; log $txt" | Tee-Object -FilePath $txt -Append
}
exit $code
