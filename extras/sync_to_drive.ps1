# Sync this project folder to Google Drive (one-way: local -> Drive).
# Excludes .venv (recreate with: uv sync).
# Excludes the raw/derived data dirs -- they are ~11 GB and stall the Drive
# upload queue, which blocks the notebooks and code behind them.
# Excludes .env (secrets must not leave the machine).
# Excludes .git (1.8 GB of objects, already backed up on the GitHub remote;
# syncing a live repo through a cloud mirror can also corrupt it).

$ErrorActionPreference = "Stop"
$Local = "C:\Users\User\servers"
$Drive = Join-Path "G:\האחסון שלי" "servers"
$log = Join-Path $env:TEMP "servers_drive_sync.log"

if (-not (Test-Path -LiteralPath $Drive)) {
    New-Item -ItemType Directory -Path $Drive -Force | Out-Null
}

# Call robocopy via cmd so Hebrew paths with spaces are quoted correctly.
$cmd = @(
    "robocopy"
    "`"$Local`""
    "`"$Drive`""
    "/E"
    "/XD", ".venv", ".venv-1", "__pycache__", ".ipynb_checkpoints", "data", "data_Q1_2026", "parquet", ".git"
    "/XF", "*.pyc", "_drive_upload.log", ".env"
    "/MT:8", "/R:1", "/W:2", "/NFL", "/NDL", "/NP", "/XO"
) -join " "

$proc = Start-Process -FilePath "cmd.exe" -ArgumentList "/c $cmd" -Wait -PassThru -NoNewWindow
$code = $proc.ExitCode
# robocopy: 0-7 = success
$ok = $code -lt 8
$line = "{0:u} exit={1} ok={2}" -f (Get-Date), $code, $ok
Add-Content -Path $log -Value $line
if (-not $ok) { exit $code }
exit 0
