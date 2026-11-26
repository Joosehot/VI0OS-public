# NVIDIA Dynamo (vLLM backend) on the same GPU and the same GGUF files, for the README table.
# Usage: powershell -File bench/dynamo.ps1 [-Requests 120] [-Concurrency 8] [-MixedOnly]
# Runs: (1) start time of each model's worker, (2) each model alone under load,
# (3) the mixed load over every model with as many workers as fit at once.
param([int]$Requests = 120, [int]$Concurrency = 8, [switch]$MixedOnly, [string]$Image = 'nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.2')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root 'bench\results'
New-Item -ItemType Directory -Force $out | Out-Null
$loadtest = Join-Path $root 'target\release\loadtest.exe'
$url = 'http://127.0.0.1:8000'

# The vLLM in this Dynamo (0.31) has no GGUF loader any more, so Dynamo runs the
# same models as AWQ int4 (its usual 4-bit format, about the size of Q4_K_M).
# name, Hugging Face repo
$models = @(
    @('llama3.2-1b', 'AMead10/Llama-3.2-1B-Instruct-AWQ'),
    @('qwen2.5-3b', 'Qwen/Qwen2.5-3B-Instruct-AWQ'),
    @('phi3.5-mini', 'thesven/Phi-3.5-mini-instruct-awq'),
    @('qwen2.5-7b', 'Qwen/Qwen2.5-7B-Instruct-AWQ'),
    @('llama3.1-8b', 'hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4')
)

# Windows PowerShell turns a native command's stderr into an error under 'Stop'.
function Docker { $ErrorActionPreference = 'Continue'; & docker.exe @args 2>&1 | ForEach-Object { "$_" } }
# Commands go in base64, because Windows PowerShell strips inner quotes from native arguments.
function B64([string]$cmd) { 'echo ' + [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($cmd)) + ' | base64 -d | bash -l' }
function Dx([string]$cmd) { Docker exec vi0-dynamo bash -c (B64 $cmd) }

function Served {
    try { (Invoke-RestMethod "$url/v1/models" -TimeoutSec 2).data.id } catch { @() }
}

function Start-Worker($m, [double]$util) {
    $name, $repo = $m
    $wargs = "--model $repo --served-model-name $name --max-model-len 4096 " +
        "--gpu-memory-utilization $util --discovery-backend file --kv-events-config '{`"enable_kv_cache_events`": false}'"
    $t = [Diagnostics.Stopwatch]::StartNew()
    Docker exec -d vi0-dynamo bash -c (B64 "python3 -m dynamo.vllm $wargs > /tmp/$name.log 2>&1") | Out-Null
    $body = @{ model = $name; messages = @(@{ role = 'user'; content = 'Hi' }); max_tokens = 1; temperature = 0 } | ConvertTo-Json -Depth 4
    while ($t.Elapsed.TotalSeconds -lt 600) {
        if ((Served) -contains $name) {
            try {
                $null = Invoke-RestMethod -Method Post "$url/v1/chat/completions" -ContentType 'application/json' -Body $body -TimeoutSec 30
                return $t.Elapsed.TotalSeconds
            } catch {}
        }
        if (-not (Dx "pgrep -f 'served-model-name $name' > /dev/null && echo up")) {
            Write-Warning "$name worker exited, log in bench/results/dynamo-$name.log"
            Dx "cat /tmp/$name.log" | Set-Content -Encoding utf8 (Join-Path $out "dynamo-$name.log")
            return $null
        }
        Start-Sleep -Milliseconds 250
    }
    return $null
}

function Stop-Worker($m) {
    $t = [Diagnostics.Stopwatch]::StartNew()
    Dx "pkill -f 'served-model-name $($m[0])'; while pgrep -f 'served-model-name $($m[0])' > /dev/null; do sleep 0.05; done"
    return $t.Elapsed.TotalSeconds
}

Docker rm -f vi0-dynamo | Out-Null
Docker run -d --name vi0-dynamo --gpus all -p 8000:8000 --shm-size 4g `
    -v vi0-hf-cache:/home/dynamo/.cache/huggingface $Image sleep infinity | Out-Null
Docker exec -u 0 vi0-dynamo chown -R dynamo /home/dynamo/.cache/huggingface
# Weights downloaded first, so a worker's start time measures loading, not the network.
$repos = ($models | ForEach-Object { "'$($_[1])'" }) -join ','
Dx "python3 -c `"from huggingface_hub import snapshot_download as d; [print(d(r)) for r in [$repos]]`""
Docker exec -d vi0-dynamo bash -c (B64 'python3 -m dynamo.frontend --discovery-backend file > /tmp/frontend.log 2>&1')
while ($true) {
    try { $null = Invoke-WebRequest "$url/health" -UseBasicParsing -TimeoutSec 2; break } catch { Start-Sleep 1 }
}

$rows = @()
foreach ($m in $(if ($MixedOnly) { @() } else { $models })) {
    $start = Start-Worker $m 0.85
    if ($null -eq $start) { $rows += [pscustomobject]@{ model = $m[0]; start_s = 'failed' }; continue }
    & $loadtest --url $url --models $m[0] --requests ([math]::Max(20, $Requests / 4)) --concurrency $Concurrency `
        --label "dynamo-$($m[0])" --out (Join-Path $out "dynamo-single-$($m[0]).json")
    $stop = Stop-Worker $m
    $rows += [pscustomobject]@{ model = $m[0]; start_s = [math]::Round($start, 2); stop_s = [math]::Round($stop, 2) }
}
if (-not $MixedOnly) { $rows | Format-Table -AutoSize | Out-String | Tee-Object (Join-Path $out 'dynamo-start.txt') }

# Mixed: as many models at once as fit, small first, each with its share of VRAM.
# vLLM needs weights + activations + a 4096-token KV cache inside its share, so 0.15 is too little even for 1B.
$share = @{ 'llama3.2-1b' = 0.25; 'qwen2.5-3b' = 0.4; 'phi3.5-mini' = 0.5; 'qwen2.5-7b' = 0.7; 'llama3.1-8b' = 0.75 }
$resident = @()
$used = 0.0
foreach ($m in $models) {
    if ($used + $share[$m[0]] -gt 0.92) { continue }
    if ($null -ne (Start-Worker $m $share[$m[0]])) { $resident += $m[0]; $used += $share[$m[0]] }
}
Write-Host "Dynamo serves at once: $($resident -join ', ')"
& $loadtest --url $url --models (($models | ForEach-Object { $_[0] }) -join ',') --requests $Requests `
    --concurrency $Concurrency --label 'dynamo-mixed' --out (Join-Path $out 'dynamo-mixed.json')
Docker rm -f vi0-dynamo | Out-Null
