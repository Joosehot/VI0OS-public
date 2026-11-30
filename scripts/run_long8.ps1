# cclong: two tiles a pass over four buffers (67108864) on step 2 = 109206512; and + serpentine = 111303664.
$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
$dir = '<home>\VI0OS\logs\fix36'; New-Item -ItemType Directory -Force $dir | Out-Null
$golden = '654D34ED465E96B313C1038907C9937246EB4DD858CE8681A0E645FBD0622EFA'
$ok = @()
foreach ($r in @(@('pair109206512', '--long --shape 128x256x16 --thread 8x16 --knob 109206512'), @('pairs111303664', '--long --shape 128x256x16 --thread 8x16 --knob 111303664'))) {
    $sub = Join-Path $dir $r[0]; New-Item -ItemType Directory -Force $sub | Out-Null
    $o = Join-Path $env:TEMP "$($r[0]).f32"
    $out = & $h --kernels ccommander --launches 0 --vi0os $v --dir $sub --cubin-args $r[1] --repeat-check 5 --save-c $o 2>&1 | ForEach-Object { "$_" }
    $right = ($out | Select-String 'RIGHT, 64').Count -gt 0
    $clean = ($out | Select-String 'repeat check: 0 differing').Count -gt 0
    $hash = if (Test-Path $o) { (Get-FileHash $o -Algorithm SHA256).Hash } else { 'none' }
    if (Test-Path $o) { Remove-Item $o }
    "$($r[0]): $(if ($right) { 'RIGHT' } else { 'NOT RIGHT' }); $(($out | Select-String 'repeat check:').Line); SHA-256 $(if ($hash -eq $golden) { 'SAME AS THE GOLDEN' } else { 'DIFFERS: ' + $hash })"
    if ($right -and $clean -and $hash -eq $golden) { $ok += ,$r }
}
if ($ok.Count -eq 0) { 'nothing clean: ncu not run'; exit 1 }
$vs = ($ok | ForEach-Object { "$($_[0])=$($_[1])" }) -join ';'
$cmd = "& '<home>\VI0OS\scripts\occupancy.ps1' -Kernel ccommander -Variants '$vs' -Clocks own -NoChampion -Launches 30"
$p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList '-ExecutionPolicy','Bypass','-Command',"`"$cmd`""
"admin exit $($p.ExitCode)"
