#!/usr/bin/env bash
#
# init.sh — one-command setup + launch for Raptor (Node UI + Python worker).
#
# What this does:
#   1. Checks the three required API keys are set as environment variables.
#      (Never hardcode secrets in this file — export them before running,
#      same reasoning as always: a script that's ever shared or committed
#      shouldn't be able to leak a key.)
#   2. Installs Node and Python dependencies.
#   3. Starts the Node UI server in the background.
#   4. Starts the Python worker in the foreground — Ctrl+C stops both.
#
# Usage (bash — Git Bash, WSL, macOS/Linux terminal):
#   export GROQ_API_KEY="..."
#   export OPENROUTER_API_KEY="..."
#   export FISH_AUDIO_API_KEY="..."
#   ./init.sh
#
# On Windows without Git Bash/WSL, this won't run directly — PowerShell
# doesn't execute .sh files. Use the $env: commands from before instead,
# or run this via Git Bash / WSL if you have either installed.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

missing=0
for var in GROQ_API_KEY OPENROUTER_API_KEY FISH_AUDIO_API_KEY; do
    if [ -z "${!var:-}" ]; then
        echo "Missing required environment variable: $var"
        missing=1
    fi
done
if [ "$missing" -eq 1 ]; then
    echo ""
    echo "Set them first, e.g.:"
    echo "  export GROQ_API_KEY=\"...\""
    echo "  export OPENROUTER_API_KEY=\"...\""
    echo "  export FISH_AUDIO_API_KEY=\"...\""
    exit 1
fi

echo "==> Installing Node dependencies..."
npm install

echo "==> Installing Python dependencies..."
PYTHON_BIN="python"
command -v python >/dev/null 2>&1 || PYTHON_BIN="python3"
"$PYTHON_BIN" -m pip install -r requirements.txt

echo "==> Starting the Node UI server..."
npm start &
NODE_PID=$!

cleanup() {
    echo ""
    echo "==> Shutting down..."
    kill "$NODE_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

sleep 2
echo "==> UI running at http://localhost:3000"
echo "==> Starting the Raptor worker (Ctrl+C stops everything)..."
"$PYTHON_BIN" raptor_worker.py
