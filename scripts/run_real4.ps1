$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
$dir = '<home>\VI0OS\logs\fix27'; New-Item -ItemType Directory -Force $dir | Out-Null
"phase 1: real matmuls (kernel CCommander ccshape), CPU check and 5 repeats"
$mm = @(
    @('k23024', '--shape 128x256x16 --thread 8x16 --knob 23024'),
    @('k23024pad5', '--shape 128x256x16 --thread 8x16 --knob 41966064'),
    @('k154096', '--shape 128x256x16 --thread 8x16 --knob 154096'),
    @('k20976pad5', '--shape 128x256x16 --thread 8x16 --knob 41964016')
)
$ok = @()
foreach ($r in $mm) {
    $sub = Join-Path $dir $r[0]; New-Item -ItemType Directory -Force $sub | Out-Null
    $out = & $h --kernels ccommander --launches 0 --vi0os $v --dir $sub --cubin-args $r[1] --repeat-check 5 2>&1 | ForEach-Object { "$_" }
    $right = ($out | Select-String 'RIGHT, 64').Count -gt 0
    $line = ($out | Select-String 'repeat check:|STOPPED' | Select-Object -First 1).Line
    "$($r[0]) [$($r[1])]: $(if ($right) { 'RIGHT' } else { 'NOT RIGHT' }); $line"
    if ($right -and $line -match 'repeat check: 0 differing') { $ok += ,$r }
}
if ($ok.Count -eq 0) { 'phase 1: nothing clean, phase 2 not run'; exit 1 }
$vs = ($ok | ForEach-Object { "$($_[0])=$($_[1])" }) -join ';'
"phase 2: ncu for [$vs]"
$cmd = "& '<home>\VI0OS\scripts\occupancy.ps1' -Variants '$vs' -Clocks own -NoChampion -Launches 30"
$p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList '-ExecutionPolicy','Bypass','-Command',"`"$cmd`""
"phase 2 exit $($p.ExitCode)"
Get-ChildItem <home>\VI0OS\logs\ncu -Directory -Filter 'occ-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1 | ForEach-Object { $_.FullName }
