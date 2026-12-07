#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export MPLCONFIGDIR="$(pwd)/.cache"
export PYTHONUTF8=1

echo ""
echo " ======================================================"
echo "  PROJECT HALO - Telemetry Observatory Dashboard"
echo " ======================================================"
echo ""

if [ -x ".venv/bin/python" ]; then
    PY_CMD="$(pwd)/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
    PY_CMD="python"
else
    echo "[ERROR] Python 3 not found. Please install Python 3.10+."
    exit 1
fi

echo "Using Python: $PY_CMD"

if ! "$PY_CMD" -c "import fastapi, uvicorn, jinja2, websockets, torch, numpy, pandas, sklearn" >/dev/null 2>&1; then
    echo ""
    echo "[INFO] First-time setup: creating .venv and installing dependencies..."
    if [ ! -x ".venv/bin/python" ]; then
        "$PY_CMD" -m venv .venv
    fi
    PY_CMD="$(pwd)/.venv/bin/python"
    "$PY_CMD" -m pip install --upgrade pip
    "$PY_CMD" -m pip install -r requirements.txt
fi

echo ""
echo "Dashboard URL: http://127.0.0.1:8000"
echo "Press Ctrl+C to stop the server."
echo ""

(sleep 2 && (command -v open >/dev/null 2>&1 && open http://127.0.0.1:8000 || (command -v xdg-open >/dev/null 2>&1 && xdg-open http://127.0.0.1:8000 || true))) &

"$PY_CMD" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --log-level info
