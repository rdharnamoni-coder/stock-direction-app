#!/usr/bin/env bash
# Written with help from Claude (Anthropic) as a coding assistant, Dec 2026; read, run and tested by the author. See README > Credits.
# One command for the whole laptop side of Milestone 3 (macOS / Linux):
#   bash run_all.sh
# 1. creates .venv and installs pinned packages   2. downloads the unseen test files
# 3. runs the 48 tests                             4. writes evidence/ (tables + figures)
# 5. starts the app at http://127.0.0.1:5000  (Ctrl+C to stop)
set -e
cd "$(dirname "$0")"

PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    v=$("$c" -c 'import sys; print("%d%02d" % sys.version_info[:2])')
    if [ "$v" -ge 310 ] && [ "$v" -le 312 ]; then PY="$c"; break; fi
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10, 3.11 or 3.12 is needed (PyTorch 2.8 has no wheels for newer versions)."
  echo "Install one from https://www.python.org/downloads/ and run this script again."; exit 1
fi
echo "== Using $($PY --version)"

for f in model/best_model.pth model/config.json model/classes.json; do
  if [ ! -f "$f" ]; then
    echo "Missing $f - copy the files from milestone2_outputs.zip (folder model/) into model/ first."; exit 1
  fi
done
[ -f model/validation_summary.json ] || echo "Note: model/validation_summary.json missing - unzip m3_export.zip into this folder for calibration + parity."

[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
echo "== Installing packages (first run takes a few minutes)"
pip install -q --upgrade pip
pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -q -r requirements.txt
pip install -q yfinance

echo "== Downloading unseen test files into examples/"
python scripts/download_unseen.py || echo "   (continuing - add any failed files by hand)"

echo "== Running the test suite"
python -m pytest -q || { echo "Some tests failed - copy the output above and send it for help."; exit 1; }

echo "== Writing evidence/ (parity, unseen, invalid, CPU time, figures)"
python scripts/generate_evidence.py

echo "== Starting the app: open http://127.0.0.1:5000   (Ctrl+C to stop)"
python app.py
