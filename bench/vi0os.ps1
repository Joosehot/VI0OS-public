# VI0OS on the same GPU and GGUF files, the same loads as bench/dynamo.ps1.
# Usage: powershell -File bench/vi0os.ps1 [-Requests 120] [-Concurrency 8]
param([int]$Requests = 120, [int]$Concurrency = 8, [switch]$SkipSwap)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root 'bench\results'
New-Item -ItemType Directory -Force $out | Out-Null
$exe = Join-Path $root 'target\release\vi0os.exe'
$loadtest = Join-Path $root 'target\release\loadtest.exe'
$url = 'http://127.0.0.1:6060'
$names = 'llama3.2-1b', 'qwen2.5-3b', 'phi3.5-mini', 'qwen2.5-7b', 'llama3.1-8b'

Push-Location $root
if (-not $SkipSwap) { & $exe swapbench --runs 3 | Tee-Object (Join-Path $out 'vi0os-swap.md') }

# The port of the daemon just stopped can stay taken for a moment; a daemon that
# cannot listen exits, so start it again rather than wait for it forever.
function Start-Daemon {
    for ($try = 0; $try -lt 30; $try++) {
        $p = Start-Process $exe -ArgumentList '--quiet' -WorkingDirectory $root -PassThru -WindowStyle Hidden
        while (-not $p.HasExited) {
            try { $null = Invoke-WebRequest "$url/v1/models" -UseBasicParsing -TimeoutSec 2; return $p } catch { Start-Sleep -Milliseconds 200 }
        }
        Start-Sleep -Seconds 1
    }
    throw 'vi0os daemon did not start'
}

# The next daemon sizes its VRAM budget from what is free, so wait until the
# workers of this one (killed with it) are gone and their memory is back.
function Stop-Daemon($p) {
    Stop-Process -Id $p.Id -Force
    while (Get-Process vi0os -ErrorAction SilentlyContinue) { Start-Sleep -Milliseconds 100 }
    Start-Sleep -Milliseconds 500
}

foreach ($n in $names) {
    $d = Start-Daemon
    & $loadtest --url $url --models $n --requests ([math]::Max(20, $Requests / 4)) --concurrency $Concurrency `
        --label "vi0os-$n" --out (Join-Path $out "vi0os-single-$n.json")
    Stop-Daemon $d
}
$d = Start-Daemon
& $loadtest --url $url --models ($names -join ',') --requests $Requests --concurrency $Concurrency `
    --label 'vi0os-mixed' --out (Join-Path $out 'vi0os-mixed.json')
Invoke-RestMethod "$url/metrics" | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 (Join-Path $out 'vi0os-mixed-metrics.json')
Stop-Daemon $d
Pop-Location
