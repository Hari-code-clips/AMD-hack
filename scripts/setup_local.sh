#!/usr/bin/env bash
# Create the local venv on Python 3.11 and install dependencies (Mac / MPS).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3.11}"
echo "== Creating venv with $($PY --version) =="
$PY -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo
echo "Done. Next:"
echo "  source .venv/bin/activate"
echo "  python -m vulnfix.data.make_sample      # generate seed dataset"
echo "  bash scripts/smoke_test.sh              # tiny end-to-end run"
