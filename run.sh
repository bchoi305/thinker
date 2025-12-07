#!/bin/bash
# Helper script to run thinker with the virtual environment
source .venv/bin/activate
python -u run_loop.py >> loop.log 2>&1
