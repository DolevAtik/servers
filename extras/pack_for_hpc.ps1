# Pack code + data for transfer to an HPC / stronger machine.
# Creates a folder (default: ..\servers_hpc_pack) ready to copy via
# scp / rsync / external drive / Google Drive.
#
# Usage (from the project root):
#   powershell -File extras\pack_for_hpc.ps1
#   powershell -File extras\pack_for_hpc.ps1 -OutDir D:\transfer\servers_hpc
#   powershell -File extras\pack_for_hpc.ps1 -SkipRawData   # code only (rebuild data on HPC)

param(
    [string]$OutDir = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) "servers_hpc_pack"),
    [switch]$SkipRawData,
    [switch]$IncludeReducedParquet
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent

Write-Host "Packing into: $OutDir"
if (Test-Path -LiteralPath $OutDir) {
    Remove-Item -LiteralPath $OutDir -Recurse -Force
}
New-Item -ItemType Directory -Path $OutDir | Out-Null

$code = @(
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".gitignore",
    "README.md",
    "HOW_TO_RUN.md",
    "prepare_training_set.py",
    "01_Data_Understanding.ipynb",
    "02_Exploratory_Data_Analysis.ipynb",
    "03_Data_Preprocessing.ipynb",
    "05_Deep_Neural_Network_PyTorch.ipynb",
    "extras\README.md",
    "extras\preprocess.py",
    "extras\train_dnn.py",
    "extras\run_hpc.sh",
    "extras\ingest.py",
    "extras\q.py",
    "extras\sync_to_drive.ps1",
    "extras\pack_for_hpc.ps1"
)

foreach ($name in $code) {
    $src = Join-Path $Root $name
    if (Test-Path -LiteralPath $src) {
        $dest = Join-Path $OutDir $name
        $destDir = Split-Path $dest -Parent
        if (-not (Test-Path -LiteralPath $destDir)) {
            New-Item -ItemType Directory -Path $destDir -Force | Out-Null
        }
        Copy-Item -LiteralPath $src -Destination $dest -Force
        Write-Host "  + $name"
    }
}

if (-not $SkipRawData) {
    $raw = Join-Path $Root "data_Q1_2026"
    if (Test-Path -LiteralPath $raw) {
        Write-Host "  + data_Q1_2026/  (this may take a while, ~11 GB)..."
        robocopy $raw (Join-Path $OutDir "data_Q1_2026") /E /MT:8 /NFL /NDL /NJH /NJS /NP | Out-Null
        if ($LASTEXITCODE -ge 8) { throw "robocopy failed with exit $LASTEXITCODE" }
    } else {
        Write-Warning "data_Q1_2026 not found -- pack code only"
    }
}

if ($IncludeReducedParquet) {
    $red = Join-Path $Root "data\training_reduced.parquet"
    if (Test-Path -LiteralPath $red) {
        New-Item -ItemType Directory -Path (Join-Path $OutDir "data") -Force | Out-Null
        Copy-Item $red (Join-Path $OutDir "data\training_reduced.parquet")
        Write-Host "  + data/training_reduced.parquet"
    }
}

$manifest = @"
servers HPC pack
created: $(Get-Date -Format o)
machine: $env:COMPUTERNAME

On the HPC / strong machine:
  1. Copy this folder to the remote host
  2. cd into it
  3. Install uv if needed:  curl -LsSf https://astral.sh/uv/install.sh | sh
  4. bash extras/run_hpc.sh              # full Q1 train
     # or: bash extras/run_hpc.sh reduced
  5. Results land in artifacts/

Notebooks 01/02/03/05 sit in the root; see HOW_TO_RUN.md.

Torch with CUDA: after uv sync, install a CUDA build if needed, e.g.
  uv pip install torch --index-url https://download.pytorch.org/whl/cu124
"@
Set-Content -Path (Join-Path $OutDir "TRANSFER.txt") -Value $manifest -Encoding UTF8

Write-Host ""
Write-Host "Done. Transfer folder: $OutDir"
Get-ChildItem -LiteralPath $OutDir | Format-Table Name, Length -AutoSize
