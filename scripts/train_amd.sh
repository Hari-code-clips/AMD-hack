#!/usr/bin/env bash
# Full fine-tune on the AMD Instinct (ROCm) box.
# Assumes torch (ROCm build) is already present (e.g. rocm/pytorch Docker image).
set -euo pipefail
cd "$(dirname "$0")/.."

# Install the HF stack (same pinned versions as local; torch already provided).
pip install -r requirements-rocm.txt

echo "== Device (expect: cuda (ROCm/AMD) — <Instinct GPU>) =="
python -m vulnfix.device

# Build the full Java dataset first (CVEfixes + JavaVFC) -> data/java_pairs.jsonl
# python -m vulnfix.data.build_java_dataset   # (data pipeline — added in the data phase)

echo "== Full LoRA fine-tune of Qwen2.5-Coder-7B =="
python -m vulnfix.train --config config/train.yaml

echo "== Evaluate base vs fine-tuned =="
python -m vulnfix.evaluate --config config/train.yaml \
    --eval-data data/eval_holdout.jsonl --out outputs/eval_report.json
