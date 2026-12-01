# The public export (prepared 2026-12-01, NOT RUN: it waits for the owner's decisions below).
#
# It never touches this repository or its GitHub remote. It makes a fresh clone next to it
# (..\VI0OS-public), rewrites THAT clone's whole history with git filter-repo (pip install
# git-filter-repo), and stops. Publishing it (a new GitHub repo) is a separate step, by hand.
#
# What it removes from every commit (from the pre-release scan, 2026-12-01):
#   - *.ncu-rep: Nsight reports hold the machine's user and host names, and the cuBLAS ones hold
#     NVIDIA's SASS (CUDA EULA 1.2(1)); their numbers stay as text in the docs.
#   - swarm/: agent prompts and briefs with home paths and the owner's instructions.
#   - tools/__pycache__/, *.cubin build output, logs/energy1/summary.txt (tracked by mistake).
#   - CLAUDE.md, if -DropClaudeMd (the owner decides: it holds the benchmark rules and the champion lines).
# What it rewrites in every commit's text (replacements.txt): the home path -> <home>, and the
# owner's first name in BENCHMARKS.md -> "the owner" if -HideName.
# Author e-mail: rewritten to -Email (the owner's GitHub noreply address) if given.
#
# After the rewrite every commit hash changes: "VO commit 4265f8e" style references in the docs
# then point at the private history only.
param([switch]$DropClaudeMd, [switch]$HideName, [string]$Email = '')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dst = Join-Path (Split-Path -Parent $root) 'VI0OS-public'
if (Test-Path $dst) { throw "$dst exists already; remove it by hand first" }
git clone --no-local $root $dst
Push-Location $dst
try {
    $paths = @('--path-glob', '*.ncu-rep', '--path', 'swarm/', '--path', 'tools/__pycache__/', '--path-glob', '*.cubin', '--path', 'logs/')
    if ($DropClaudeMd) { $paths += @('--path', 'CLAUDE.md') }
    git filter-repo --invert-paths @paths --force
    $home_ = [Environment]::GetFolderPath('UserProfile')
    $rules = @(
        "$home_==><home>",
        ($home_ -replace '\\', '/') + '==><home>',
        ('/' + ($home_.Substring(0, 1).ToLower()) + ($home_.Substring(2) -replace '\\', '/')) + '==><home>'
    )
    if ($HideName) { $rules += 'The idea (the owner)==>The idea (the owner)' }
    $rf = Join-Path $env:TEMP 'vi0os-replacements.txt'
    $rules | Set-Content $rf -Encoding utf8
    git filter-repo --replace-text $rf --force
    if ($Email -ne '') {
        $mm = Join-Path $env:TEMP 'vi0os-mailmap.txt'
        $old = git log -1 --format='%ae'
        "Joosehot <$Email> <$old>" | Set-Content $mm -Encoding utf8
        git filter-repo --mailmap $mm --force
    }
    git gc --prune=now --aggressive
    "export ready in $dst; size:"
    git count-objects -vH
} finally { Pop-Location }
