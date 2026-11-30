#!/usr/bin/env bash
# SegScribble launcher for macOS / Linux.
#   First run: creates a private Python environment in .venv and installs the requirements.
#   Usage:     ./run_segscribble.sh [path/to/dataset_folder]
#   With no argument it opens the data folder next to this script (created if missing).
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    echo "Setting up SegScribble (first run only)..."
    PY=""
    for cand in python3.12 python3.11 python3.10 python3; do
        if command -v "$cand" >/dev/null 2>&1 && \
           "$cand" -c "import sys, tkinter; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >/dev/null 2>&1; then
            PY="$cand"; break
        fi
    done
    if [ -z "$PY" ]; then
        echo "ERROR: Could not find Python 3.10, 3.11 or 3.12 with Tkinter."
        echo "Install Python 3.12 (python.org installer on macOS; python3-tk package on Linux) and run again."
        exit 1
    fi
    echo "Using: $PY"
    "$PY" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip >/dev/null
    if ! .venv/bin/python -m pip install -r requirements.txt; then
        rm -rf .venv
        echo "Setup failed. See README.md."
        exit 1
    fi
    echo "Setup complete."
fi

DATA="${1:-$(pwd)/data}"
mkdir -p "$DATA"
exec .venv/bin/python -m SegScribble "$DATA"
