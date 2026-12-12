#!/bin/bash
# Double-click on macOS. Creates a private Python environment the first time, then opens the app.
cd "$(dirname "$0")" || exit 1
[ -x .venv/bin/python ] || python3 -m venv .venv || { echo "Python 3.10 or newer is required."; read -r; exit 1; }
if ! .venv/bin/python -c "import lightgbm, sklearn, pandas" 2>/dev/null; then
  echo "Installing dependencies (first run only)..."
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt || { echo "Install failed."; read -r; exit 1; }
  if ! .venv/bin/python -c "import lightgbm" 2>/dev/null; then
    echo "LightGBM needs OpenMP on macOS. Run:  brew install libomp   then start this again."
    read -r; exit 1
  fi
fi
.venv/bin/python src/serve.py "$@" || { echo "Could not start (see the message above)."; read -r; }
