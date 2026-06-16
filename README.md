# Vulnerability-Aware Java Model

> TCS × AMD AI Hackathon · Track 3 (Fine-tuning) · **FINETUNING_001**

Fine-tune an **open-source** code LLM (**Qwen2.5-Coder**, Apache-2.0) to fix Java
security vulnerabilities **more accurately, consistently, and policy-compliantly
than a prompt-only baseline** — and prove it with a quantifiable before/after
comparison. The heavy fine-tune runs on **AMD Instinct GPUs via ROCm**.

See [RESEARCH.md](RESEARCH.md) for the full, fact-checked design rationale.

## The idea in one line

Teach a code model to stop suggesting insecure-but-common Java patterns (string-
concatenated SQL, trust-all TLS, MD5 password hashing) and instead reliably
produce the secure fix (`PreparedStatement`, default trust store, PBKDF2) — then
measure the improvement.

## Develop local → train on AMD

The **same code** runs on your Mac and on the AMD box. The only difference is
which PyTorch build is installed; `vulnfix/device.py` auto-selects the device
(ROCm reuses the CUDA API, so AMD GPUs appear as `"cuda"`).

| Stage | Where | Model |
|---|---|---|
| Pipeline dev + smoke test | Mac (MPS/CPU) | `Qwen2.5-Coder-0.5B/1.5B-Instruct` |
| Full fine-tune | AMD Instinct (ROCm) | `Qwen2.5-Coder-7B-Instruct` |

## Quick start (local)

```bash
# 1. Set up the environment (Python 3.11)
bash scripts/setup_local.sh
source .venv/bin/activate

# 2. Tiny end-to-end smoke test: data -> LoRA train -> before/after demo
bash scripts/smoke_test.sh
```

## On AMD (later)

The AMD-hosted **JupyterLab** kernel has no shell/Claude Code, so the full run is
packaged as **one self-contained notebook**:

- **`vulnfix_amd_train.ipynb`** — upload it to the AMD JupyterLab kernel and *Run
  All*. It installs the pinned HF stack (leaving the ROCm torch untouched), mines
  the **full** CVEfixes Java split, builds the CVE-disjoint split, LoRA-fine-tunes
  Qwen2.5-Coder-7B, and runs the Semgrep + validity-gated **base-vs-fine-tuned**
  eval — all from one `CFG` cell. It inlines the *tested* `vulnfix/` modules; it's
  regenerated (not hand-edited) by `python scripts/build_notebook.py`, which
  compile-checks every cell.

```bash
# Equivalent shell path on a ROCm box with a terminal (torch from the rocm/pytorch image):
git pull
bash scripts/train_amd.sh
```

## Layout

```
vulnfix_amd_train.ipynb  # self-contained AMD/ROCm training notebook (the AMD deliverable)
vulnfix/
  device.py            # device-agnostic helper (mps / cpu / cuda==ROCm)
  prompts.py           # vulnerable -> fix chat format
  train.py             # LoRA fine-tune (transformers Trainer + peft)
  infer.py             # generate a fix; --demo = base vs fine-tuned
  evaluate.py          # before/after harness (+ CWE-removal hook)
  data/
    make_sample.py     # generates the seed dataset (8 real Java CWE fixes)
    sample_pairs.jsonl # generated; smoke-test data + demo seeds
    build_dataset.py   # tokenize pairs (prompt-masked) into a HF dataset
config/
  smoke.yaml           # tiny local run
  train.yaml           # full AMD run
scripts/
  setup_local.sh  smoke_test.sh  train_amd.sh
  build_notebook.py    # regenerates vulnfix_amd_train.ipynb from the vulnfix/ modules
```

## Status

- [x] Research + stack locked ([RESEARCH.md](RESEARCH.md))
- [x] Portable project scaffold + seed dataset + smoke-test pipeline
- [x] Real data pipeline — **1,528 Java pairs** mined from CVEfixes (56 CWEs) + 8 gold seeds → `train.jsonl` (1,416) / `holdout.jsonl` (120)
- [x] Local validation — full pipeline trains end-to-end on MPS (smoke + real-data sanity run); adapter saves. Full fine-tune is a GPU job by design.
- [x] Eval scoring — Semgrep CWE-removal metric (base vs fine-tuned), validated on gold (**100% strict / 83% any-finding**). Taint-only CWEs (cmd-injection, path-traversal) deferred to Vul4J PoV tests.
- [ ] **Full 7B fine-tune on AMD Instinct** ← next (`bash scripts/train_amd.sh`)
- [ ] Demo UI (before/after)

### Evaluation

```bash
pip install -r requirements-eval.txt
python -m vulnfix.eval.semgrep_scan      # validate the scorer on gold pairs
python -m vulnfix.evaluate --config config/train.yaml \
    --eval-data data/holdout.jsonl --out outputs/eval_report.json   # base vs fine-tuned
```

### Data pipeline

```bash
python -m vulnfix.data.make_sample          # 8 gold textbook pairs
python -m vulnfix.data.build_java_dataset --target-pairs 1500   # mine CVEfixes (HTTP-streamed)
python -m vulnfix.data.split_dataset        # -> data/train.jsonl + data/holdout.jsonl
```

## Stack

Qwen2.5-Coder (Apache-2.0) · LoRA via PEFT + transformers · CVEfixes + JavaVFC
(train) / Vul4J (held-out eval) · AMD ROCm 6.2. Versions pinned in
`requirements.txt` to match AMD's documented ROCm set.
