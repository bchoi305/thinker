#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=.

echo "Starting orchestrator loop..."
python run_loop.py &
LOOP_PID=$!

echo "Starting API service..."
python run_api.py

kill $LOOP_PID || true

