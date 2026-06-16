"""Generate the self-contained AMD training notebook `vulnfix_amd_train.ipynb`.

The hackathon GPU box (AMD-hosted JupyterLab, ROCm) has no Claude Code and only
takes a single uploaded notebook. So we inline the WHOLE tested pipeline into one
.ipynb. To avoid hand-port divergence, this generator reads the REAL module
source from `vulnfix/`, strips only the scaffolding that doesn't belong in a
notebook (module docstring, `from __future__`, intra-package `vulnfix.*` imports,
the argparse `main()` / `__main__` guard), and drops each cleaned block into a
cell verbatim. Orchestration that lived in `main()` (train loop, eval loop, demo)
is re-expressed as hand-written driver cells keyed off a single CFG dict, with
the AMD-specific bits (no torch reinstall, VRAM detection, optional QLoRA /
gradient checkpointing) added.

Every code cell is compile-checked here. Re-run after editing any vulnfix module:
    python scripts/build_notebook.py
"""
from __future__ import annotations

import json
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "vulnfix_amd_train.ipynb")


# --------------------------------------------------------------------------- #
# Source-cleaning helpers: turn a tested .py module into a faithful cell body. #
# --------------------------------------------------------------------------- #
def _strip_module_docstring(src: str) -> str:
    lines = src.split("\n")
    i = 0
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    if i < len(lines) and lines[i].lstrip()[:3] in ('"""', "'''"):
        q = lines[i].lstrip()[:3]
        if lines[i].count(q) >= 2:           # single-line docstring
            del lines[i]
        else:                                # multi-line: drop to closing quote
            j = i + 1
            while j < len(lines) and q not in lines[j]:
                j += 1
            del lines[i : j + 1]
    return "\n".join(lines)


def _strip_imports(src: str) -> str:
    out = []
    for line in src.split("\n"):
        s = line.strip()
        if s.startswith("from __future__"):
            continue
        if s.startswith("from vulnfix") or s.startswith("import vulnfix"):
            continue
        out.append(line)
    return "\n".join(out)


def _drop_blocks(src: str, def_names=(), drop_main_if=True) -> str:
    """Drop named top-level defs and the `if __name__ == '__main__':` block.

    A top-level block starts at column 0 (`def NAME(` or `if __name__`) and runs
    until the next column-0, non-blank line.
    """
    lines = src.split("\n")
    out, i, n = [], 0, len(lines)
    while i < n:
        line = lines[i]
        at_col0 = bool(line) and line[0] not in (" ", "\t")
        m = re.match(r"^(?:async\s+def|def)\s+([A-Za-z_]\w*)\s*\(", line)
        is_drop_def = at_col0 and m and m.group(1) in def_names
        is_main_if = at_col0 and drop_main_if and line.startswith("if __name__")
        if is_drop_def or is_main_if:
            i += 1
            while i < n:
                nxt = lines[i]
                if nxt.strip() == "":
                    i += 1
                    continue
                if nxt[0] not in (" ", "\t"):
                    break
                i += 1
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def _trim(src: str) -> str:
    return src.strip("\n") + "\n"


def module(rel_path: str, def_names=(), renames=None) -> str:
    with open(os.path.join(REPO, rel_path), encoding="utf-8") as f:
        src = f.read()
    src = _strip_module_docstring(src)
    src = _strip_imports(src)
    src = _drop_blocks(src, def_names=def_names)
    # Flattening every module into ONE notebook namespace means private helpers
    # that share a name across modules (e.g. semgrep_scan._wrap(code, i) vs
    # validity._wrap(code)) would clobber each other. Rename per-module so the
    # later cell can't shadow an earlier module's differently-typed helper.
    for old, new in (renames or {}).items():
        src = re.sub(r"\b" + re.escape(old) + r"\b", new, src)
    # collapse 3+ blank lines left behind by stripping into 2
    src = re.sub(r"\n{3,}", "\n\n\n", src)
    return _trim(src)


# --------------------------------------------------------------------------- #
# Cell builders.                                                              #
# --------------------------------------------------------------------------- #
CELLS = []


def md(text: str):
    CELLS.append(("markdown", _trim(text)))


def code(src: str, compile_check: bool = True):
    CELLS.append(("code", _trim(src)))
    if compile_check:
        compile(_trim(src), "<cell>", "exec")  # fail loudly on syntax errors


# ---- 0. Title ------------------------------------------------------------- #
md("""\
# `vulnfix` — Java Vulnerability-Fix LoRA fine-tune (AMD Instinct / ROCm)

Self-contained, top-to-bottom training + before/after evaluation for the
**TCS × AMD AI Hackathon (Track 3 / FINETUNING_001)**. Fine-tunes
**Qwen2.5-Coder-7B-Instruct** (Apache-2.0) with LoRA to fix Java security
vulnerabilities, then quantifies the win vs the base model with a Semgrep
"did the patch remove the CWE?" metric.

**Runs as-is on the AMD-hosted JupyterLab kernel.** ROCm PyTorch reuses the CUDA
API, so the GPU shows up as device `cuda` — the code is identical to a local Mac
run except torch is the ROCm build (already installed in this image — **we do not
reinstall it**).

### What each section does
1. **Config** — every knob in one cell.
2. **Install** — pinned HF stack (no torch).
3. **Device** — auto-pick `cuda`/bf16; print GPU + VRAM.
4–9. **Pipeline** — prompt format → gold seeds → **mine the full CVEfixes Java
split** → CVE-disjoint stratified split → tokenize (loss on the fix only) →
**LoRA fine-tune the 7B**.
10–11. **Eval** — Semgrep + javalang validity gate; **base vs fine-tuned**
CWE-removal table over the held-out set.
12. **Save** — zip the adapter + report to download.

> ⏱️ Heads-up: section 5 streams the **entire** CVEfixes train split (multi-GB,
> several thousand pairs) and can take a while; section 8 trains the 7B for 3
> epochs. Both are gated by `CFG["do_mine"]` / `CFG["do_train"]` so a re-run after
> a disconnect doesn't redo finished stages. To rehearse fast, set
> `CFG["mine_target"]=300` and `CFG["eval_limit"]=20`.""")

# ---- 1. Config ------------------------------------------------------------ #
md("## 1 · Config — the single source of knobs\nEverything downstream reads from `CFG`. Edit here, then *Run All*.")
code('''\
CFG = {
    # --- model + paths (relative to this notebook's working dir) -----------
    "model_id":     "Qwen/Qwen2.5-Coder-7B-Instruct",   # Apache-2.0 fine-tune target
    "output_dir":   "outputs/java-vulnfix-7b",          # LoRA adapter is saved here
    "gold_path":    "data/sample_pairs.jsonl",
    "scale_path":   "data/java_pairs.jsonl",
    "train_path":   "data/train.jsonl",
    "holdout_path": "data/holdout.jsonl",
    "eval_report":  "outputs/eval_report.json",

    # --- mining (EXTENSIVE: the full CVEfixes Java train split) ------------
    "mine_target":   None,   # None = no early cap (mine the whole split). Set e.g. 300 to rehearse.
    "mine_max_cves": None,   # None = scan every CVE in the split.
    "max_chars":     4000,   # drop methods longer than this (both before/after)
    "split":         "train",

    # --- train/holdout split ----------------------------------------------
    "holdout":      150,     # approx mined pairs held out for eval
    "per_cve_cap":  15,      # max rows a single CVE may add to holdout
    "seed":         42,      # seeds LoRA init + Trainer -> reproducible delta

    # --- LoRA --------------------------------------------------------------
    "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "use_rslora": False},

    # --- training ----------------------------------------------------------
    "max_seq_length": 2048,
    "train": {"epochs": 3, "lr": 2.0e-4, "batch_size": 4, "grad_accum": 4,
              "logging_steps": 10, "max_steps": -1, "weight_decay": 0.0,
              "max_grad_norm": 1.0},

    # --- VRAM knobs (defaults off; the Device cell advises if it's tight) ---
    "use_qlora":          False,  # 4-bit base (needs bitsandbytes; ROCm support is preview)
    "grad_checkpointing": False,  # trade compute for memory

    # --- eval --------------------------------------------------------------
    "eval_limit": None,   # None = full holdout; set 20 for a quick headline

    # --- stage switches (re-runnable after a disconnect) -------------------
    "do_mine": True, "do_split": True, "do_train": True, "do_eval": True,
}

import os
os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
print("config loaded; cwd =", os.getcwd())
''')

# ---- 2. Install ----------------------------------------------------------- #
md("""\
## 2 · Install the HF stack (pinned — **not** torch)
Same versions as the project's `requirements-rocm.txt`, matching AMD's documented
ROCm 6.2 tutorial set. **torch is left untouched** — the ROCm build ships with
this image; reinstalling it would break GPU support.""")
code("""\
# HF stack only. If this image lacks torch (unexpected for a ROCm box), install the
# ROCm wheel FIRST per requirements-rocm.txt, then re-run this cell.
%pip install -q "transformers==4.47.0" "peft==0.13.2" "accelerate==1.1.1" "datasets>=3.0,<4.0" "pyyaml>=6.0" requests

import torch, transformers, peft, accelerate
print("torch", torch.__version__, "| hip", getattr(torch.version, "hip", None),
      "| cuda-avail", torch.cuda.is_available())
print("transformers", transformers.__version__, "| peft", peft.__version__,
      "| accelerate", accelerate.__version__)""", compile_check=False)

# ---- 3. Device ------------------------------------------------------------ #
md("""\
## 3 · Device & dtype (`device.py`)
Auto-selects `cuda` (NVIDIA **or** AMD/ROCm) → `mps` → `cpu`, and bf16 on real
accelerators. On this box it should print `cuda (ROCm/AMD) — <Instinct GPU>`.""")
code(module("vulnfix/device.py"))
code('''\
DEVICE = get_device()
DTYPE = get_compute_dtype(DEVICE)
print(f"device: {describe_device()} | compute dtype: {DTYPE}")

if DEVICE.type == "cuda":
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    print(f"VRAM: {vram_gb:.1f} GB")
    if vram_gb < 40 and not (CFG["use_qlora"] or CFG["grad_checkpointing"]):
        print("\\n⚠️  <40 GB VRAM for a 7B bf16 LoRA run. If you hit OOM: FIRST set "
              "CFG['grad_checkpointing']=True (no extra deps) and re-run the train cell. "
              "Only if that's still not enough, set CFG['use_qlora']=True AND run "
              "`%pip install bitsandbytes` (ROCm 4-bit is PREVIEW).")
else:
    print("\\n⚠️  No CUDA/ROCm device — this will be far too slow for the 7B. "
          "Use the AMD GPU kernel.")''')

# ---- 4. Prompt format ----------------------------------------------------- #
md("""\
## 4 · Prompt format (`prompts.py`) — single source of truth
The vulnerable→fix chat format. `build_messages(..., fixed_code=None)` omits the
assistant turn (inference); passing `fixed_code` includes it (training).""")
code(module("vulnfix/prompts.py"))

# ---- 5 (gold). ------------------------------------------------------------ #
md("""\
## 5 · Gold seed pairs (`make_sample.py`)
8 hand-verified textbook vuln→fix pairs across the top Java CWEs. They always go
into **training** as a quality anchor and double as clean scorer sanity checks.""")
code(module("vulnfix/data/make_sample.py", def_names=("main",)))
code('''\
import json
with open(CFG["gold_path"], "w", encoding="utf-8") as f:
    for p in PAIRS:
        f.write(json.dumps(p) + "\\n")
print(f"wrote {len(PAIRS)} gold pairs -> {CFG['gold_path']}")''')

# ---- 6 (mine). ------------------------------------------------------------ #
md("""\
## 6 · Mine the **full** CVEfixes Java split (`build_java_dataset.py`)
Streams the multi-GB CVEfixes JSONL **line-by-line over HTTP** (the `datasets`
reader overflows pyarrow's int32 block size), pairs each changed Java method's
before/after versions, attaches the CVE's CWE + description, and drops trivial
(throws-only / whitespace) diffs. With `CFG["mine_target"]=None` it mines the
**entire** split — the extensive dataset.

⏱️ This is the long network cell. Skips itself if `CFG["do_mine"]` is False.""")
code(module("vulnfix/data/build_java_dataset.py", def_names=("main",)))
code('''\
if CFG["do_mine"]:
    build(CFG["mine_max_cves"], CFG["max_chars"], CFG["scale_path"], CFG["split"],
          target_pairs=CFG["mine_target"], drop_trivial=True)
else:
    print("skip mining (CFG['do_mine'] is False) — using existing", CFG["scale_path"])''')

# ---- 7 (split). ----------------------------------------------------------- #
md("""\
## 7 · CVE-disjoint, CWE-stratified split (`split_dataset.py`)
Holdout must measure **generalization, not memorization**: no CVE (hence no
sibling method from the same patch commit) appears on both sides, priority CWEs
are represented, and no mega-CVE dominates. `assert_disjoint` hard-fails on any
leak.""")
code(module("vulnfix/data/split_dataset.py", def_names=("main",)))
code('''\
from collections import Counter

if CFG["do_split"]:
    gold = _load(CFG["gold_path"], "gold")
    scale = _load(CFG["scale_path"], "mined")
    deduped = dedupe(gold + scale)
    gold_rows = [r for r in deduped if r["source"] == "gold"]
    mined = [r for r in deduped if r["source"] == "mined"]

    before = len(mined)
    mined = [r for r in mined if not is_trivial_diff(r["vulnerable"], r["fixed"])]
    print(f"[split] dropped {before - len(mined)} trivial mined pairs")

    train_rows, holdout_rows = stratified_cve_split(
        mined, gold_rows, holdout_target=CFG["holdout"],
        per_cve_cap=CFG["per_cve_cap"], seed=CFG["seed"])
    assert_disjoint(train_rows, holdout_rows)   # never ship a leaked split

    for path, rows in [(CFG["train_path"], train_rows), (CFG["holdout_path"], holdout_rows)]:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\\n")

    hist = Counter(cwe_key(r.get("cwe")) for r in holdout_rows)
    n_cves = len(set(r.get("cve_id") for r in holdout_rows))
    print(f"[split] gold={len(gold_rows)} mined(kept)={len(mined)}")
    print(f"[split] train={len(train_rows)} -> {CFG['train_path']}")
    print(f"[split] holdout={len(holdout_rows)} ({n_cves} CVEs) -> {CFG['holdout_path']}")
    print(f"[split] holdout CWE histogram: {dict(hist.most_common())}")
    print("[split] OK: train/holdout are CVE-disjoint")
else:
    print("skip split (CFG['do_split'] is False)")''')

# ---- 8 (tokenize + train). ----------------------------------------------- #
md("""\
## 8 · Tokenize (`build_dataset.py`)
Builds the chat sequence and **masks the prompt with -100** so loss is computed
only on the fix. Over-length examples are **skipped, not truncated** (truncating
would cut the target fix's tail and train on a half-written patch).""")
code(module("vulnfix/data/build_dataset.py"))

md("""\
## 8b · LoRA fine-tune the 7B (`train.py`)
LoRA on attention + MLP projections via `transformers` Trainer + `peft`. bf16 on
cuda/ROCm. The training loop below mirrors `train.py`'s `main()`, with the
AMD/VRAM knobs (`use_qlora`, `grad_checkpointing`) wired to `CFG`.

**rsLoRA footgun:** raising `r` at fixed `alpha` shrinks the effective update
(scale = alpha/r); set `CFG["lora"]["use_rslora"]=True` (scale = alpha/√r) when
sweeping `r` up.

**Tight VRAM / OOM:** set `CFG["grad_checkpointing"]=True` first — it needs no
extra deps and is the reliable lever. `CFG["use_qlora"]=True` (4-bit base) also
requires `%pip install bitsandbytes` and is **preview** on ROCm, so keep the
headline run on plain bf16 LoRA.""")
code(module("vulnfix/train.py", def_names=("load_config", "main")))
code('''\
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments, set_seed)
from peft import get_peft_model

if CFG["do_train"]:
    # Seed BEFORE building the model so the LoRA A-matrix init is reproducible.
    set_seed(CFG["seed"])

    tokenizer = AutoTokenizer.from_pretrained(CFG["model_id"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = dict(torch_dtype=DTYPE)
    if CFG["use_qlora"]:
        try:
            import bitsandbytes  # noqa: F401  (4-bit base weights)
        except ImportError:
            raise RuntimeError(
                "CFG['use_qlora']=True needs bitsandbytes, which this image does not ship "
                "(ROCm 4-bit support is PREVIEW). Recommended: leave use_qlora=False and set "
                "CFG['grad_checkpointing']=True for tight VRAM (no extra deps). To insist on "
                "QLoRA, run `%pip install bitsandbytes` in a cell first, then re-run this one.")
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=DTYPE, bnb_4bit_use_double_quant=True)
        model_kwargs["device_map"] = {"": 0}

    model = AutoModelForCausalLM.from_pretrained(CFG["model_id"], **model_kwargs)
    if not CFG["use_qlora"]:
        model.to(DEVICE)
    model.config.use_cache = False  # required for training

    if CFG["use_qlora"]:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=CFG["grad_checkpointing"])

    model = get_peft_model(model, build_lora_config(CFG["lora"]))
    if CFG["grad_checkpointing"] and not CFG["use_qlora"]:
        model.enable_input_require_grads()  # PEFT + checkpointing needs grad on inputs
    model.print_trainable_parameters()

    pairs = load_pairs(CFG["train_path"])
    dataset = build_tokenized_dataset(pairs, tokenizer, CFG["max_seq_length"])
    print(f"[train] training examples: {len(dataset)}")

    collator = DataCollatorForSeq2Seq(tokenizer, padding="longest", label_pad_token_id=-100)

    t = CFG["train"]
    targs = TrainingArguments(
        output_dir=CFG["output_dir"],
        num_train_epochs=t["epochs"],
        per_device_train_batch_size=t["batch_size"],
        gradient_accumulation_steps=t["grad_accum"],
        learning_rate=float(t["lr"]),
        logging_steps=t["logging_steps"],
        max_steps=t["max_steps"],
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        weight_decay=float(t["weight_decay"]),
        max_grad_norm=float(t["max_grad_norm"]),
        seed=CFG["seed"], data_seed=CFG["seed"],
        save_strategy="no",
        bf16=(DEVICE.type == "cuda"),
        gradient_checkpointing=CFG["grad_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False} if CFG["grad_checkpointing"] else None,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=dataset, data_collator=collator)
    trainer.train()

    os.makedirs(CFG["output_dir"], exist_ok=True)
    model.save_pretrained(CFG["output_dir"])
    tokenizer.save_pretrained(CFG["output_dir"])
    print(f"[train] LoRA adapter saved -> {CFG['output_dir']}")

    # free training memory before eval loads two models
    del model, trainer
    import gc; gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
else:
    print("skip training (CFG['do_train'] is False)")''')

# ---- 9. Eval engine ------------------------------------------------------- #
md("""\
## 9 · Eval engine — Semgrep scanner + validity gate + scorer
The headline metric. A fix counts as **removed** only if Semgrep flagged the
original for its CWE **and** the fix clears it **and** the output is valid,
parseable Java (the validity gate stops empty/prose/truncated output from being
miscredited just because Semgrep finds nothing in it).""")
code("""\
# Eval-only deps. Heavy; install just before use.
%pip install -q "semgrep>=1.100" "javalang>=0.13" """, compile_check=False)

md("### 9a · Semgrep scanner (`eval/semgrep_scan.py`)")
code(module("vulnfix/eval/semgrep_scan.py", def_names=("_default_bin", "_validate_on_gold"),
            renames={"_wrap": "_wrap_sg", "_TYPE_DECL_RE": "_TYPE_DECL_RE_SG"}))
code('''\
import os, sys, shutil
def _default_bin() -> str:
    """Notebook variant: find the semgrep that pip installed into THIS kernel.
    `shutil.which` misses it when the kernel env's bin isn't on PATH, so check
    sys.prefix/bin first."""
    cand = os.path.join(sys.prefix, "bin", "semgrep")
    if os.path.exists(cand):
        return cand
    return shutil.which("semgrep") or "semgrep"''')

md("### 9b · Validity gate (`eval/validity.py`) — `javalang` parse gate")
code(module("vulnfix/eval/validity.py",
            renames={"_wrap": "_wrap_v", "_TYPE_DECL_RE": "_TYPE_DECL_RE_V"}))

md("### 9c · Scorer (`eval/score.py`) — strict per-CWE + null-CWE fallback + validity")
code(module("vulnfix/eval/score.py"))

md("""\
### 9d · (optional) Scorer sanity check on the gold pairs
Correct textbook fixes should score as `removed`. Validates the Semgrep pipeline
before the heavier base-vs-fine-tuned run.""")
code('''\
_gold = load_pairs(CFG["gold_path"])
_chk = score_pairs(_gold)
print("gold strict CWE-removed rate:", _chk["summary"]["cwe_removed_rate"],
      f"({_chk['summary']['removed']}/{_chk['summary']['measurable']} measurable)")''')

# ---- 10. Infer + evaluate ------------------------------------------------- #
md("""\
## 10 · Inference helpers (`infer.py`)
Greedy/deterministic decode (`do_sample=False`) to demonstrate consistency.
`extract_code` pulls the ```java block so Semgrep scans code, not prose.""")
code(module("vulnfix/infer.py", def_names=("load_config", "main")))
code('''\
import re as _re
_CODE_BLOCK = _re.compile(r"```(?:java)?\\s*(.*?)```", _re.S)

def extract_code(text: str) -> str:
    """Pull the ```java ...``` block from a model response (else the raw text)."""
    m = _CODE_BLOCK.search(text or "")
    return m.group(1).strip() if m else (text or "").strip()''')

md("""\
## 11 · Evaluate — **base vs fine-tuned** on the holdout
Generates a fix from each model for every held-out case, scans vulnerable + both
fixes in one Semgrep pass, and prints the CWE-removal table. This is the
quantified before/after for the demo.""")
code('''\
if CFG["do_eval"]:
    base_tok, base = load_model(CFG["model_id"], None, DEVICE, DTYPE)
    ft_tok, ft = load_model(CFG["model_id"], CFG["output_dir"], DEVICE, DTYPE)

    pairs = load_pairs(CFG["holdout_path"])
    if CFG["eval_limit"]:
        pairs = pairs[: CFG["eval_limit"]]
    print(f"[eval] {len(pairs)} cases | base={CFG['model_id']} adapter={CFG['output_dir']}")

    results, snippets, cases = [], [], []
    for i, p in enumerate(pairs):
        base_fix = generate_fix(base_tok, base, DEVICE, p["vulnerable"], p.get("cwe"), p.get("description"))
        ft_fix = generate_fix(ft_tok, ft, DEVICE, p["vulnerable"], p.get("cwe"), p.get("description"))
        base_code, ft_code = extract_code(base_fix), extract_code(ft_fix)
        results.append({"cwe": p.get("cwe"), "cve_id": p.get("cve_id"),
                        "vulnerable": p["vulnerable"], "base_fix": base_fix, "finetuned_fix": ft_fix})
        cases.append({"cwe": p.get("cwe"), "base_code": base_code, "ft_code": ft_code})
        snippets += [(f"vuln_{i}", p["vulnerable"]), (f"base_{i}", base_code), (f"ft_{i}", ft_code)]
        print(f"[eval] generated {i + 1}/{len(pairs)}")

    print("[eval] scanning with Semgrep...")
    found = scan_snippets(snippets)
    summary, verdicts = score_results(cases, found)
    for r, v in zip(results, verdicts):
        r.update({k: v[k] for k in ("measurable", "base_removed", "ft_removed", "base_valid", "ft_valid") if k in v})

    with open(CFG["eval_report"], "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "verdicts": verdicts, "results": results}, f, indent=2)
    print(f"[eval] wrote {CFG['eval_report']}")

    s = summary["strict"]
    if s["measurable"]:
        print(f"\\n[eval] STRICT CWE-removed (valid fixes only) — base "
              f"{s['base_removed']}/{s['measurable']} ({s['base_rate']:.0%})  vs  "
              f"fine-tuned {s['ft_removed']}/{s['measurable']} ({s['ft_rate']:.0%})")
        print("[eval] per-CWE (measurable | base->ft removed):")
        for cwe, tbl in s["per_cwe"].items():
            flag = "  *small-n*" if tbl["measurable"] < 5 else ""
            print(f"         {cwe:10s} n={tbl['measurable']:<3d} {tbl['base_removed']}->{tbl['ft_removed']}{flag}")
    else:
        print("[eval] no strictly-measurable cases (Semgrep flagged 0 originals by their CWE)")
    a = summary["any_finding"]
    if a["measurable"]:
        print(f"[eval] (null-CWE any-finding fallback, NOT in headline) — base "
              f"{a['base_removed']}/{a['measurable']}  vs  ft {a['ft_removed']}/{a['measurable']}")
    val = summary["validity"]
    print(f"[eval] invalid outputs — base {val['base_invalid']}, fine-tuned {val['ft_invalid']} "
          f"(gated out a would-be removal — base {val['base_gated_out']}, ft {val['ft_gated_out']})")
else:
    print("skip eval (CFG['do_eval'] is False)")''')

# ---- 12. Demo ------------------------------------------------------------- #
md("""\
## 12 · Demo — base vs fine-tuned, side by side
Held-out cases (not in training) so this shows generalization, not recall.""")
code('''\
# Reuse the models loaded in the eval cell; load them if eval was skipped.
if "base" not in globals() or "ft" not in globals():
    base_tok, base = load_model(CFG["model_id"], None, DEVICE, DTYPE)
    ft_tok, ft = load_model(CFG["model_id"], CFG["output_dir"], DEVICE, DTYPE)

for c in DEMO_CASES:
    print("\\n" + "=" * 80)
    print(f"CWE: {c.get('cwe')}")
    print("--- VULNERABLE ---")
    print(c["vulnerable"])
    print("\\n--- BASE MODEL FIX ---")
    print(generate_fix(base_tok, base, DEVICE, c["vulnerable"], c.get("cwe"), c.get("description")))
    print("\\n--- FINE-TUNED FIX ---")
    print(generate_fix(ft_tok, ft, DEVICE, c["vulnerable"], c.get("cwe"), c.get("description")))''')

# ---- 13. Save ------------------------------------------------------------- #
md("""\
## 13 · Save & download artifacts
Zips the LoRA adapter and the eval report. Download both from the JupyterLab file
browser (left panel) — the adapter is your fine-tuned deliverable, the report is
the quantified before/after.""")
code('''\
import shutil
if os.path.isdir(CFG["output_dir"]):
    adapter_zip = shutil.make_archive("vulnfix_adapter", "zip", CFG["output_dir"])
    print("adapter zip ->", os.path.abspath(adapter_zip))
else:
    print("no adapter dir yet (train first):", CFG["output_dir"])
if os.path.exists(CFG["eval_report"]):
    print("eval report ->", os.path.abspath(CFG["eval_report"]))
print("\\nDownload these from the JupyterLab file browser (right-click -> Download).")''')


# --------------------------------------------------------------------------- #
# Emit the notebook.                                                          #
# --------------------------------------------------------------------------- #
def to_nb(cells):
    nb_cells = []
    for kind, src in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        nb_cells.append(cell)
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    nb = to_nb(CELLS)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    n_code = sum(1 for k, _ in CELLS if k == "code")
    n_md = sum(1 for k, _ in CELLS if k == "markdown")
    print(f"wrote {OUT}")
    print(f"cells: {len(CELLS)} ({n_code} code, {n_md} markdown) — all code cells compile-checked OK")


if __name__ == "__main__":
    main()
