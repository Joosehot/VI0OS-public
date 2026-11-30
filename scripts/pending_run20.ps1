$h = '<home>\VI0OS\tools\ncuhost\target\release\ncuhost.exe'; $v = '<home>\VI0OS\target\release\vi0os.exe'
Push-Location <home>\VI0OS; & cargo build --release 2>&1 | Select-Object -Last 1; Pop-Location
& $v cubin ccommander --shape 128x256x16 --thread 8x16 --knob 545264 --a 0x4000000000 --b 0x3000000000 --c 0x5000000000 --out "$env:TEMP\g1.cubin" 2>&1 | Out-Null
& $v cubin ccommander --shape 128x256x16 --thread 8x16 --knob 20976 --a 0x4000000000 --b 0x3000000000 --c 0x5000000000 --out "$env:TEMP\g2.cubin" 2>&1 | Out-Null
if ((Get-FileHash "$env:TEMP\g1.cubin").Hash -eq (Get-FileHash "$env:TEMP\g2.cubin").Hash) { 'STOP: knob 524288 does not change the cubin (stale vi0os.exe?)'; exit 1 }
'vi0os.exe current'
$dir = '<home>\VI0OS\logs\fix20'; New-Item -ItemType Directory -Force $dir | Out-Null
"phase 1 (kernel CCommander ccshape and the probes, VI0OS HEAD)"
$mm = @(@('k545264', '--shape 128x256x16 --thread 8x16 --knob 545264'), @('k1069552', '--shape 128x256x16 --thread 8x16 --knob 1069552'), @('k2118128', '--shape 128x256x16 --thread 8x16 --knob 2118128'), @('k4215280', '--shape 128x256x16 --thread 8x16 --knob 4215280'), @('pad1', '--shape 128x256x16 --thread 8x16 --knob 8409584'), @('pad2', '--shape 128x256x16 --thread 8x16 --knob 16798192'), @('pad3', '--shape 128x256x16 --thread 8x16 --knob 25186800'), @('pad4', '--shape 128x256x16 --thread 8x16 --knob 33575408'), @('pad5', '--shape 128x256x16 --thread 8x16 --knob 41964016'), @('pad6', '--shape 128x256x16 --thread 8x16 --knob 50352624'), @('pad7', '--shape 128x256x16 --thread 8x16 --knob 58741232'), @('d4k20976', '--shape 128x256x4 --thread 8x16 --knob 20976'), @('d4k152048', '--shape 128x256x4 --thread 8x16 --knob 152048'))
$ok = @()
foreach ($r in $mm) {
    $sub = Join-Path $dir $r[0]; New-Item -ItemType Directory -Force $sub | Out-Null
    $out = & $h --kernels ccommander --launches 0 --vi0os $v --dir $sub --cubin-args $r[1] --repeat-check 5 2>&1 | ForEach-Object { "$_" }
    $right = ($out | Select-String 'RIGHT, 64').Count -gt 0
    $line = ($out | Select-String 'repeat check:|STOPPED' | Select-Object -First 1).Line
    "$($r[0]) [$($r[1])]: $(if ($right) { 'RIGHT' } else { 'NOT RIGHT' }); $line"
    if ($right -and $line -match 'repeat check: 0 differing') { $ok += ,$r }
}
$probes = @(@('replay', '--replay'))
foreach ($n in 0, 1, 6, 7) { $probes += ,@("s$n", "--bankprobe $n --probe-stay") }
foreach ($f in 64, 256, 512, 1024, 2048, 4096) { $probes += ,@("slen$f", "--bankprobe 0 --probe-stay --probe-len $f") }
foreach ($f in 64, 1024, 4096) { $probes += ,@("w1len$f", "--bankprobe 0 --probe-stay --probe-warps1 --probe-len $f") }
$pok = @()
foreach ($r in $probes) {
    $sub = Join-Path $dir $r[0]; New-Item -ItemType Directory -Force $sub | Out-Null
    $out = & $h --kernels champion --launches 0 --vi0os $v --dir $sub --cubin-args $r[1] 2>&1 | ForEach-Object { "$_" }
    $right = ($out | Select-String 'RIGHT, 64').Count -gt 0
    "$($r[0]) [$($r[1])]: $(if ($right) { 'RIGHT' } else { 'NOT RIGHT: ' + (($out | Select-Object -Last 2) -join ' ') })"
    if ($right) { $pok += ,$r }
}
if ($ok.Count -eq 0 -and $pok.Count -eq 0) { 'phase 1: nothing clean, phase 2 not run'; exit 1 }
$vs = ($ok | ForEach-Object { "$($_[0])=$($_[1])" }) -join ';'
$ps = ($pok | ForEach-Object { "$($_[0])=$($_[1])" }) -join ';'
"phase 2: ncu for [$vs] and probes [$ps]"
$p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList '-ExecutionPolicy','Bypass','-File','<home>\VI0OS\scripts\probes2_admin.ps1','-Variants',"`"$vs`"",'-Probes',"`"$ps`""
"phase 2 exit $($p.ExitCode)"
Get-ChildItem <home>\VI0OS\logs\ncu -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 2 | ForEach-Object { $_.FullName }
