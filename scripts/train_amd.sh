#!/usr/bin/env bash
# Full fine-tune on the AMD Instinct (ROCm) box.
# Assumes torch (ROCm build) is already present (e.g. rocm/pytorch Docker image).
set -euo pipefail
cd "$(dirname "$0")/.."

# Install the HF stack (same pinned versions as local; torch already provided).
pip install -r requirements-rocm.txt

echo "== Device (expect: cuda (ROCm/AMD) — <Instinct GPU>) =="
python -m vulnfix.device

echo "== Build the dataset (CVEfixes mined pairs + gold seeds) =="
python -m vulnfix.data.make_sample                                   # 8 gold pairs
python -m vulnfix.data.build_java_dataset --target-pairs 3000 \
    --out data/java_pairs.jsonl                                      # mined Java pairs
python -m vulnfix.data.split_dataset --holdout 150                   # -> data/train.jsonl + data/holdout.jsonl

echo "== Full LoRA fine-tune of Qwen2.5-Coder-7B =="
python -m vulnfix.train --config config/train.yaml

echo "== Evaluate base vs fine-tuned on the holdout (Semgrep CWE-removal) =="
pip install -r requirements-eval.txt
python -m vulnfix.evaluate --config config/train.yaml \
    --eval-data data/holdout.jsonl --out outputs/eval_report.json
