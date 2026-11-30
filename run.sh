#!/usr/bin/env bash
# FILE: run.sh - same as RUN.bat for macOS / Linux.
set -e
cd "$(dirname "$0")"
[ -f .env ] || { echo "Copy your .env file into this folder first."; exit 1; }
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python -m pytest -q   # self-tests first, before the optional libraries
for pkg in "langgraph>=0.2" "chromadb>=0.5" "flashrank>=0.2" "opentelemetry-sdk>=1.20"; do
  pip install -q "$pkg" || echo "$pkg not installed, using the built-in fallback."
done
python -m equitypulse backends || echo "A library failed its check. Set its EP_ setting to builtin in .env."
python -m equitypulse all
streamlit run app.py
