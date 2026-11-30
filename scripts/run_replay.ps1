$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
$dir = '<home>\VI0OS\logs\fix23'; New-Item -ItemType Directory -Force $dir | Out-Null
# A list of one probe: the comma keeps it a list of one pair (2026-11-30: without it the pair was
# unrolled into two strings).
$probes = @(@('replay0', '--replay --replay-mode 0'), @('replay4', '--replay --replay-mode 4'), @('replay5', '--replay --replay-mode 5'), @('replay6', '--replay --replay-mode 6'))
$pok = @()
foreach ($r in $probes) {
    $sub = Join-Path $dir $r[0]; New-Item -ItemType Directory -Force $sub | Out-Null
    $out = & $h --kernels champion --launches 0 --vi0os $v --dir $sub --cubin-args $r[1] 2>&1 | ForEach-Object { "$_" }
    $right = ($out | Select-String 'RIGHT, 64').Count -gt 0
    $kind = ($out | Select-String 'REPLAY PROBE').Count -gt 0
    "$($r[0]) [$($r[1])]: $(if ($right) { 'RIGHT' } else { 'NOT RIGHT' }); replay kernel built: $kind"
    if ($right -and $kind) { $pok += ,$r }
}
if ($pok.Count -eq 0) { 'nothing clean, ncu not run'; exit 1 }
$ps = ($pok | ForEach-Object { "$($_[0])=$($_[1])" }) -join ';'
$p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList '-ExecutionPolicy','Bypass','-File','<home>\VI0OS\scripts\probes2_admin.ps1','-Variants','""','-Probes',"`"$ps`""
"ncu exit $($p.ExitCode)"
Get-ChildItem <home>\VI0OS\logs\ncu -Directory -Filter 'probe-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | ForEach-Object { $_.FullName }
