# Fetches the benchmark models (GGUF) from Hugging Face.
# Usage: powershell -File scripts/fetch.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

$models = Join-Path $root 'models'
New-Item -ItemType Directory -Force $models | Out-Null
$hf = 'https://huggingface.co'
$files = @(
    'bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf',
    'bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q4_K_M.gguf',
    'bartowski/Phi-3.5-mini-instruct-GGUF/resolve/main/Phi-3.5-mini-instruct-Q4_K_M.gguf',
    'bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf',
    'bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf'
)
foreach ($f in $files) {
    $dst = Join-Path $models (Split-Path -Leaf $f)
    if (Test-Path $dst) { continue }
    curl.exe -L --fail -C - -o "$dst.part" "$hf/$f"
    Move-Item "$dst.part" $dst
}
