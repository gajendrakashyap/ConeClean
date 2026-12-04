#!/bin/bash
# One-click launcher for Real-Time Ultrasound Anonymizer GUI
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -d ".venv" ]; then
    source ".venv/bin/activate"
fi

python3 -m gui.app "$@"
