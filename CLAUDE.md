# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`vulnfix` — a LoRA fine-tune of **Qwen2.5-Coder** (Apache-2.0) that fixes Java
security vulnerabilities better than a prompt-only baseline, built for the TCS ×
AMD AI Hackathon (Track 3 / FINETUNING_001). The whole project is structured
around one deliverable: a **quantified before/after** comparison (base model vs
fine-tuned) on a "did the patch remove the CWE?" metric.

Read [RESEARCH.md](RESEARCH.md) for the fact-checked stack rationale and
[README.md](README.md) for status. The big-picture decisions live there; don't
re-derive them.

## The core design constraint: local dev → AMD train, same code

The single most important architectural fact: **the same code runs on a Mac
(MPS/CPU) and on the AMD Instinct box (ROCm), with only the torch build
differing.** ROCm reuses the CUDA API, so AMD GPUs appear as device `"cuda"`.

- `vulnfix/device.py` is the linchpin — it auto-selects `cuda` (NVIDIA *or*
  AMD/ROCm) > `mps` > `cpu`, and picks `bf16` on real accelerators / `fp32` on
  MPS/CPU. **Never hardcode a device or dtype elsewhere; always go through
  `device.py`.** When you add a code path that touches devices, it must keep
  working unchanged on all three.
- HF library versions are **pinned identically** in `requirements.txt` (local)
  and `requirements-rocm.txt` (AMD) to match AMD's documented ROCm 6.2 tutorial
  set. Only torch is installed differently per platform. Don't bump these
  casually — the point is byte-identical behavior across the handoff.
- Configs encode the local↔AMD difference, not the code: `config/smoke.yaml`
  (0.5B, capped steps — pipeline proof), `config/local_real.yaml` (0.5B on real
  data — sanity only, MPS is too slow for a real run), `config/local_extensive.yaml`
  (0.5B over the **full** mined split, `max_steps`-bounded — the most "train on
  extensive data" a Mac/MPS can honestly do; proves the full data trains end-to-end,
  still not the headline), `config/train.yaml` (7B, full dataset, full epochs — the
  real AMD run). Each carries a `lora:` block (see Train below).
  **All use a Qwen `-Instruct` checkpoint on purpose:** the pipeline depends on the
  ChatML template (`prompts.py`) and a ```java fence in the output (`extract_code`) —
  do **not** swap to a `-Base` model.

## Pipeline architecture (data → train → eval)

Everything is plain `transformers` Trainer + `peft` (deliberately not a
higher-level wrapper like TRL's SFTTrainer, for API stability across versions).

1. **Prompt format** (`vulnfix/prompts.py`) — the *single source of truth* for
   the vulnerable→fix chat format (system/user/assistant). Both training and
   inference build messages here. `build_messages(..., fixed_code=None)` omits
   the assistant turn for inference; passing `fixed_code` includes it for
   training. Change the format here and nowhere else.

2. **Data** (`vulnfix/data/`):
   - `make_sample.py` → 8 hand-verified gold textbook pairs (`sample_pairs.jsonl`).
   - `build_java_dataset.py` → mines real Java vulnerable→fixed *method* pairs
     from CVEfixes by **HTTP-streaming the JSONL line-by-line** (the multi-GB
     files overflow pyarrow's int32 block size, so we never use the `datasets`
     reader and stop early once we have enough pairs). A **trivial-diff filter**
     (`is_trivial_diff` / `normalize_for_triviality`) drops pairs whose before/after
     differ only in `throws` clauses or whitespace — they teach "fix CWE-X = delete
     a throws clause" (label noise). Output: `data/java_pairs.jsonl`.
   - `split_dataset.py` → all gold goes to TRAIN (the quality anchor); mined pairs
     are split so holdout measures **generalization, not memorization**. The old
     split shuffled-and-sliced and leaked 115/120 holdout CVEs into train (sibling
     methods from the same patch commit). The split is now **CVE-disjoint**,
     **CWE-stratified** (priority CWEs filled to a floor first), and **per-CVE-capped**
     (no mega-CVE dominates holdout) via `stratified_cve_split`; `assert_disjoint`
     hard-fails the run if any CVE id or exact vulnerable string crosses the split.
     → `data/train.jsonl` + `data/holdout.jsonl`.
   - `build_dataset.py` → tokenizes pairs and **masks prompt tokens with -100**
     so loss is computed only on the fix (`_mask_and_check`). Over-length examples
     are **skipped, not truncated** — truncating used to silently cut the target
     fix's tail and train on a half-written patch. JSONL row keys: `vulnerable`/`fixed`
     (required), `cwe`/`cve_id`/`description`/`explanation` (optional).

3. **Train** (`vulnfix/train.py`) — loads config YAML, builds the adapter via
   `build_lora_config` (reads the `lora:` block — `r`/`alpha`/`dropout`/`use_rslora`),
   applies LoRA to Qwen/Llama attention+MLP projections (`LORA_TARGET_MODULES`),
   trains, saves the adapter to `output_dir`. `bf16` only on cuda. **rsLoRA footgun:**
   raising `r` at fixed `alpha` silently shrinks the effective update (scale =
   alpha/r); set `use_rslora: true` (scale = alpha/√r) when sweeping `r` upward.

4. **Infer** (`vulnfix/infer.py`) — greedy/deterministic decode (`do_sample=False`)
   on purpose, to demonstrate consistency. `--demo` runs hardcoded held-out
   `DEMO_CASES` through base vs fine-tuned side by side.

5. **Eval** — the headline metric. `vulnfix/evaluate.py` generates fixes from base
   + fine-tuned, then drives three `vulnfix/eval/` modules:
   - `semgrep_scan.py` — the scanner engine. Runs Semgrep's rule packs over
     vulnerable/base/fine-tuned snippets in **one pass** (`scan_snippets`), wrapping
     each with common imports so type-aware rules resolve (`_wrap`/`_COMMON_IMPORTS`).
     `score_pairs` + the `__main__` self-check (`_validate_on_gold`) score raw pairs.
   - `validity.py` — the **validity gate** (`is_valid_java`): a pure-Python `javalang`
     *parse* gate (not a compile gate). Semgrep reports CWE *absence*, so empty/
     prose/truncated/gutted output trivially "has no finding"; this requires
     non-empty, parseable Java with real content before a fix can count as removed.
   - `score.py` — pure (no torch/Semgrep), unit-testable scoring (`score_results`).
     Two separate tracks: a **strict per-CWE headline** over cases with a real CWE
     label, and a **null-CWE any-finding fallback** kept *off* the headline so the
     weaker criterion can't silently inflate it. A fix is "removed" only if Semgrep
     clears the CWE **AND** the output passes the validity gate.

   Core rule throughout: a case counts toward a rate **only if Semgrep flagged the
   original vulnerable code for its CWE** ("measurable"); otherwise it's excluded —
   a silent miss is never scored as a success. Taint-based CWEs (cmd-injection,
   path-traversal) are invisible to snippet-level static analysis and are deferred
   to Vul4J PoV tests.

## Commands

```bash
# Local setup (Python 3.11) + tiny end-to-end smoke test (data→train→demo)
bash scripts/setup_local.sh && source .venv/bin/activate
bash scripts/smoke_test.sh

# Individual stages (run as modules from repo root, with venv active)
python -m vulnfix.device                                   # print selected device
python -m vulnfix.data.make_sample                         # 8 gold pairs
python -m vulnfix.data.build_java_dataset --target-pairs 1500   # mine CVEfixes
python -m vulnfix.data.split_dataset                       # train + holdout split
python -m vulnfix.train  --config config/smoke.yaml        # LoRA fine-tune
python -m vulnfix.infer  --config config/smoke.yaml --demo # base vs fine-tuned
python -m vulnfix.infer  --model <hf_id> --input bug.java --cwe "CWE-89"

# Fast unit tests (pure logic — no model download, no Semgrep run; ~2s)
pytest -q                          # all 41
pytest tests/test_score.py -q      # a single file
pytest -k validity -q              # by keyword

# Evaluation (heavy dep — install only when needed)
pip install -r requirements-eval.txt
python -m vulnfix.eval.semgrep_scan                        # validate scorer on gold pairs
python -m vulnfix.evaluate --config config/train.yaml \
    --eval-data data/holdout.jsonl --out outputs/eval_report.json --limit 20

# Full run on the AMD Instinct (ROCm) box (torch from rocm/pytorch Docker image)
bash scripts/train_amd.sh

# Regenerate the self-contained AMD JupyterLab notebook (compile-checks every cell)
python scripts/build_notebook.py        # -> vulnfix_amd_train.ipynb
```

`vulnfix_amd_train.ipynb` is the **AMD deliverable**: one self-contained notebook
for the AMD-hosted JupyterLab kernel (no shell/Claude Code there). It is the bash
`train_amd.sh` flow as notebook cells — install (no torch) → mine the full
CVEfixes split → split → LoRA-train the 7B → Semgrep eval — driven by one `CFG`
cell, with VRAM-aware knobs (`grad_checkpointing` first for OOM; `use_qlora` is
gated + preview on ROCm). **Do not hand-edit the `.ipynb`** — it is generated by
`scripts/build_notebook.py`, which inlines the *real* `vulnfix/` module source
(stripping only CLI/`__main__`/intra-package imports) so it never drifts from the
tested code. Edit a module or the generator, then re-run it. The only
notebook-specific adaptations: two private helpers renamed to avoid single-
namespace collisions (`semgrep_scan._wrap`→`_wrap_sg`, `validity._wrap`→`_wrap_v`,
and the matching `_TYPE_DECL_RE`), and a notebook `_default_bin` that finds the
pip-installed `semgrep`.

There is no linter or build step. Verification has three tiers: `pytest` (41 fast,
pure-logic tests — masking/truncation, the CVE-disjoint split, trivial-diff filter,
LoRA wiring, scoring, and the validity gate; no model or Semgrep needed), the
end-to-end smoke test (`scripts/smoke_test.sh`) for the pipeline, and
`python -m vulnfix.eval.semgrep_scan`'s gold-pair self-check for the Semgrep scorer
(needs `requirements-eval.txt`).

## Conventions

- Always invoke modules as `python -m vulnfix.<module>` from the repo root — the
  package uses absolute `vulnfix.*` imports.
- `data/` and `outputs/` are gitignored (only `data/.gitkeep` is tracked); large
  artifacts, adapters, and mined datasets are regenerated, not committed.
- `demo/` (untracked) is the before/after demo UI — a frontend surface, so the
  Hallmark skill applies to changes there.
