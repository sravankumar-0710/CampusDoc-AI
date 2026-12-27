#!/usr/bin/env bash
# CampusDoc AI — macOS / Linux Setup Helper
# Usage: chmod +x setup.sh && ./setup.sh
set -euo pipefail

echo "=== CampusDoc AI Local Setup (macOS / Linux) ==="

if ! command -v python3 >/dev/null 2>&1; then
  echo "[MISSING] Python 3.10+ is required."
  exit 1
fi
echo "[OK] $(python3 --version)"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if ! command -v ollama >/dev/null 2>&1; then
  echo "[MISSING] Install Ollama from https://ollama.com/download (macOS: brew install ollama)"
  exit 1
fi
echo "[OK] $(ollama --version)"

if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "[INFO] Starting Ollama server in background..."
  ollama serve >/tmp/ollama.log 2>&1 &
  sleep 3
fi

ollama pull qwen2.5:3b
ollama pull nomic-embed-text

if [ ! -f "sample_docs/AI_DS_Academic_Handbook_Sample.pdf" ]; then
  python -m src.sample_pdf
fi

echo "=== Setup Complete! ==="
echo "Launch the app with: source .venv/bin/activate && streamlit run app.py"
