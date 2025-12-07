#!/bin/bash
echo "Installing all project dependencies..."
source .venv/bin/activate
pip install -e .
echo "Done. You can now run 'bash run.sh'"
