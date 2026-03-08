#!/usr/bin/env bash
# setup.sh — one-shot setup for the project
# Run this once before starting the server.

set -e

echo "=== Creating virtual environment ==="
python3 -m venv venv
source venv/bin/activate

echo "=== Installing dependencies ==="
pip install --upgrade pip
pip install -r requirements.txt

echo "=== Downloading dataset and building embeddings ==="
python prepare_embeddings.py

echo "=== Running fuzzy clustering ==="
python clustering.py

echo ""
echo "=== Setup complete. Start the server with: ==="
echo "  source venv/bin/activate"
echo "  uvicorn main:app --reload --port 8000"
