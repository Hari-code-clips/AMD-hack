#!/usr/bin/env bash
# Tiny end-to-end pipeline check on the Mac: data -> LoRA train -> infer.
# Proves the pipeline works and is portable; does NOT produce a good model.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate

echo "== Device =="
python -m vulnfix.device

echo
echo "== Generate seed dataset =="
python -m vulnfix.data.make_sample

echo
echo "== LoRA fine-tune (0.5B, capped steps) =="
python -m vulnfix.train --config config/smoke.yaml

echo
echo "== Before vs after (base vs fine-tuned) =="
python -m vulnfix.infer --config config/smoke.yaml --demo
