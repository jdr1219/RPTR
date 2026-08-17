# start.ps1 — one-file setup + launch for Raptor (Node UI + Python worker).
#
# What this does:
#   1. Checks the three required API keys are set as environment variables
#      for this session (set them with $env:VAR="..." before running, or
#      setx VAR "..." to persist across sessions — see below).
#   2. Installs Node and Python dependencies.
#   3. Starts the Node UI server in the background.
#   4. Starts the Python worker in the foreground — Ctrl+C stops both
#      (the Node server and its child process are killed via taskkill /T
#      so nothing gets left running in the background).
#
# Usage:
#   $env:GROQ_API_KEY="..."
#   $env:OPENROUTER_API_KEY="..."
#   $env:FISH_AUDIO_API_KEY="..."
#   .\start.ps1
#
# If PowerShell blocks the script with an "execution policy" error, run
# this once first (allows local scripts for your user only):
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

Set-Location -Path $PSScriptRoot

$requiredVars = @("GROQ_API_KEY", "OPENROUTER_API_KEY", "FISH_AUDIO_API_KEY")
$missing = @()
foreach ($var in $requiredVars) {
    if (-not (Get-Item "Env:$var" -ErrorAction SilentlyContinue)) {
        $missing += $var
    }
}
if ($missing.Count -gt 0) {
    Write-Host "Missing required environment variable(s): $($missing -join ', ')" -ForegroundColor Red
    Write-Host ""
    Write-Host "Set them first, e.g.:"
    Write-Host '  $env:GROQ_API_KEY="..."'
    Write-Host '  $env:OPENROUTER_API_KEY="..."'
    Write-Host '  $env:FISH_AUDIO_API_KEY="..."'
    exit 1
}

Write-Host "==> Installing Node dependencies..."
npm install
if ($LASTEXITCODE -ne 0) { Write-Host "npm install failed" -ForegroundColor Red; exit 1 }

Write-Host "==> Installing Python dependencies..."
python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed" -ForegroundColor Red; exit 1 }

Write-Host "==> Starting the Node UI server..."
$nodeProcess = Start-Process -FilePath "cmd.exe" -ArgumentList "/c npm start" -PassThru -WindowStyle Hidden

try {
    Start-Sleep -Seconds 2
    Write-Host "==> UI running at http://localhost:3000"
    Write-Host "==> Starting the Raptor worker (Ctrl+C stops everything)..."
    python raptor_worker.py
}
finally {
    Write-Host ""
    Write-Host "==> Shutting down..."
    if ($nodeProcess -and -not $nodeProcess.HasExited) {
        # /T kills the whole process tree — cmd.exe alone wouldn't take
        # the node.exe it spawned down with it otherwise.
        taskkill /PID $nodeProcess.Id /T /F | Out-Null
    }
}
