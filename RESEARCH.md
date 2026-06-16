# Vulnerability-Aware Java Model — Research Foundation

> TCS × AMD AI Hackathon · Track 3 (Fine-tuning) · Use case **FINETUNING_001**
> Goal: fine-tune a code LLM to produce **more accurate, consistent, policy-aligned fixes for Java security vulnerabilities** than prompt-only approaches, and prove it with a quantifiable **before vs. after** demo.
> Workflow: develop locally on Apple Silicon (MPS/CPU) → run the heavy fine-tune on **AMD Instinct GPUs via ROCm**.

Compiled from a fact-checked deep-research pass (22 sources, 25 claims verified 3-vote adversarial). Confidence tags below reflect how well each item is sourced. Last updated 2026-06-12.

---

## TL;DR — Recommended stack

| Layer | Choice | Why |
|---|---|---|
| **Base model (local dev)** | `Qwen/Qwen2.5-Coder-0.5B-Instruct` | Fits Apple Silicon MPS; same family as the AMD fine-tune target so the pipeline is identical. **Instruct** variant: the pipeline relies on its ChatML template (`prompts.py`) and a ```java fence (eval `extract_code`) — a `-Base` checkpoint would break tokenization/eval. (Configs use 0.5B for the smoke test; 1.5B-Instruct is the heavier local option.) |
| **Base model (AMD fine-tune target)** | `Qwen/Qwen2.5-Coder-7B-Instruct` | Apache-2.0, SOTA-class code repair, the exact family AMD uses in its own ROCm tutorials |
| **Training data** | **CVEfixes** (real before/after pairs; **the only source wired today**) + *JavaVFC / MoreFixes (planned supplements, not yet mined)* | Real vulnerable→fixed Java pairs, permissive licenses |
| **Held-out eval set** | **Vul4J** (79 reproducible Java CVEs w/ PoV tests) | Lets us *functionally* verify a patch, not just eyeball it |
| **Method** | **LoRA** (default) / **QLoRA** (VRAM-saver) via HuggingFace **PEFT + TRL + transformers** | Officially documented by AMD on ROCm 6.2 / MI300X |
| **Eval metric** | **"Did the patch remove the CWE?"** via static analysis (CodeQL/Semgrep) + Vul4J PoV test pass/fail | A real number for the before/after comparison |

---

## 1. The use case, in plain terms

LLMs are good at writing Java, but when asked to *fix a security vulnerability* a prompt-only base model often:
- produces a fix that compiles but **doesn't actually remove the vulnerability** (e.g. patches the symptom, not the CWE),
- is **inconsistent** (different answer each run), or
- ignores **secure-coding policy** (uses a banned API, weak crypto, etc.).

We fine-tune a code model on **real Java vulnerable→fixed pairs** so it learns the *patterns* of correct remediation. Then we show, side by side:

> **Base model** → insecure / wrong fix &nbsp;&nbsp;vs.&nbsp;&nbsp; **Fine-tuned model** → correct, secure patch — with a metric proving the difference.

That measurable delta is the entire pitch to judges, and it directly exercises AMD hardware (the fine-tune runs on Instinct/ROCm).

---

## 2. Base model selection

**Recommendation: Qwen2.5-Coder.** Use **1.5B locally**, fine-tune **7B on AMD**.

- Ships in six sizes — `0.5B / 1.5B / 3B / 7B / 14B / 32B`, each with **Base** (fine-tunable) and **Instruct** variants. *(verified 3-0, arXiv:2409.12186, Qwen blog)*
- **SOTA across 10+ code benchmarks including code repair** *(verified 2-0-1 — core fact solid; caveat: repair benchmarks are general bug-repair, not security-specific, so "good at vuln fixing" is a reasonable inference, not measured)*.
- **Licenses:** `0.5B / 1.5B / 7B / 14B / 32B` are **Apache-2.0**; only **3B** is the restrictive Qwen-Research license. → **Avoid 3B.** Our picks (1.5B, 7B) are both Apache-2.0 — clean for enterprise/TCS. *(verified 3-0)*
- **AMD-showcase bonus:** AMD's official ROCm fine-tuning tutorials use the Qwen2.5 family — so we're on AMD's documented happy path.

**Exact HuggingFace IDs:**
```
Qwen/Qwen2.5-Coder-1.5B          # local dev base
Qwen/Qwen2.5-Coder-1.5B-Instruct # local dev (instruct variant)
Qwen/Qwen2.5-Coder-7B            # AMD fine-tune target
Qwen/Qwen2.5-Coder-7B-Instruct
```

**Fallback base model:** **StarCoder2** (`bigcode/starcoder2-3b | -7b | -15b`). 15B matches/exceeds CodeLlama-34B and beats DeepSeek-Coder-33B on code reasoning. *(verified 3-0, arXiv:2402.19173)* CodeLlama / DeepSeek-Coder are viable but were **not** independently benchmarked for Java/license/ROCm fit in this round.

> ⚠️ **Time check (today is June 2026):** "SOTA" for Qwen2.5-Coder is anchored to Sept 2024. A newer **Qwen3-Coder** or DeepSeek successor may now exist. Qwen2.5-Coder remains the *verified safe default* (AMD documents it). If a newer Apache/MIT, ROCm-friendly model is a drop-in upgrade, swapping is low-risk — the PEFT/TRL pipeline is identical. **Action: 10-min check for a newer model before locking the final run.**

---

## 3. Datasets

We need **real Java `vulnerable code → fixed code` pairs** to build instruction-tuning examples.

| Dataset | What it gives us | Size | License | Role |
|---|---|---|---|---|
| **CVEfixes** | `code_before` / `code_after` + diff at commit/file/method level, CWE-labeled | 11,873 CVEs · 272 CWEs · 138,974 functions | source MIT, data **CC BY 4.0** | **Primary** train pairs (filter to Java) |
| **JavaVFC** | Java-only vuln-fixing commits (built from 34k Java repos — **no language filtering needed**) | 784 verified + 16,837 extended | open (Zenodo) | **Primary** train pairs (clean 784 subset) |
| **Vul4J** | Java CVEs each with human patch **+ Proof-of-Vulnerability tests** | 79 reproducible (of 129) | open (Zenodo) | **Held-out eval** — functional verification |
| **MoreFixes** | Language-filterable CVE-fix commits | 35,276 commits · 29,203 CVEs | open (Zenodo) | Optional scale supplement |

*(All four verified 3-0 for counts + structure.)*

**Plan:** Train on **CVEfixes (Java-filtered) + JavaVFC-784**. Keep **Vul4J held out** so its PoV tests give an honest functional score. Pull in **MoreFixes** only if Java yield is too small.

> **Open question:** actual yield of clean, deduped Java function pairs after filtering + removing Vul4J overlap. If too small → augment with JavaVFC-extended (16,837, auto-labeled, lower precision) or MoreFixes.

---

## 4. Fine-tuning approach

**LoRA via HuggingFace PEFT + TRL + transformers** — officially documented by AMD on **Instinct MI300X / ROCm 6.2** using `LoraConfig` + `SFTTrainer`. *(verified 3-0)*

- **LoRA = safe default** on ROCm (no quantization dependency).
- **QLoRA = VRAM-saver.** `bitsandbytes` (the 4/8-bit backend) **gained ROCm 6.2+ support, now in main branch, pip-installable** with prebuilt wheels for MI200/MI300/MI350. **But it's officially labeled "preview/experimental."** *(verified 3-0)*
  - Two refuted-as-stale claims (0-3): the old "you must build the multi-backend fork from source" story — that's **superseded** by main-branch PyPI wheels.
  - AMD's own QLoRA tutorial still source-builds bitsandbytes (`rocm6.2_internal_testing`) as a documented fallback.

**Decision:** Start with **plain LoRA** (lowest risk, the demo path). Treat **QLoRA** as a fallback only if 7B doesn't fit available VRAM.

**Known-good pinned AMD environment** *(verified 3-0)*:
```
Docker: rocm/pytorch:rocm6.2.3_ubuntu22.04_py3.10_pytorch_release_2.3.0
transformers==4.47.0   trl==0.12.0   peft==0.13.2   accelerate==1.1.1
ROCm 6.2.3 · PyTorch 2.3.0
```
*(These are AMD's tutorial-tested versions, not an AMD-wide decree; newer ROCm/PyTorch builds exist in 2026 — start from this known-good set.)*

> **Open question:** measured VRAM footprint for 1.5B/7B LoRA vs QLoRA on real MI300X — not pinned to a primary source here; derive during build.

---

## 5. Evaluation & demo  ⚠️ *(synthesized — weakest-sourced section, validate before relying)*

The headline metric judges will understand instantly: **"Did the patch remove the CWE?"**

Measure base-model vs fine-tuned output with:
1. **Static analysis** — run **CodeQL** and/or **Semgrep** on `before` vs `after`; count whether the security alert disappears.
2. **Functional correctness** — run **Vul4J PoV tests**: a real pass/fail that the vulnerability is actually closed *and* the code still works.

This yields a clean scoreboard:

| | Base model | Fine-tuned (ours, on AMD) |
|---|---|---|
| CWE removed (static analysis) | X% | **Y%** |
| Vul4J PoV tests passed | A/79 | **B/79** |
| Consistency (same fix across runs) | low | **high** |

> ⚠️ The eval *tools* (CodeQL/Semgrep) and the exact "CWE-removal-rate" metric are **standard in vuln-repair literature but were not independently citation-verified** in this round. Vul4J's PoV tests *are* verified (Zenodo 6383527). Treat the static-analysis tooling as a recommended design to validate first.
>
> **Open question:** what scores do prompt-only baselines hit in 2023–2025 Java vuln-repair papers? Need this to frame our "before vs after" against the literature.

---

## 6. What we'll build (pipeline)

```
[CVEfixes + JavaVFC]  →  filter to Java, build instruction pairs (vulnerable → fixed + explanation)
        │
        ▼
[LoRA fine-tune Qwen2.5-Coder-7B]  ← runs on AMD Instinct / ROCm   ★ hardware showcase
        │
        ▼
[Eval harness]  → CodeQL/Semgrep CWE-removal + Vul4J PoV tests, base vs fine-tuned
        │
        ▼
[Demo UI]  → paste vulnerable Java → side-by-side base fix vs ours + the metric
```

**Local-first split:**
- **On the Mac now:** data pipeline, instruction-pair builder, device-agnostic LoRA script, eval harness, demo UI, + a tiny smoke-test fine-tune on `1.5B` to prove the pipeline runs end-to-end.
- **On AMD later:** `git pull`, `pip install -r requirements.txt`, run the same script on `7B` with the full dataset.

**Why it wins:** real AMD/ROCm GPU utilization (not an API wrapper) + a quantified security improvement + obvious enterprise/Java relevance for TCS.

---

## 7. Open questions to close before/while building

1. **Newer base model?** Quick check for Qwen3-Coder / DeepSeek successor (Apache/MIT + ROCm) before locking the final run.
2. **Java pair yield** after filtering CVEfixes + JavaVFC and removing Vul4J overlap — big enough, or augment?
3. **Baseline scores** from 2023–2025 Java vuln-repair papers to frame our improvement.
4. **LoRA vs QLoRA on MI300X** — measured VRAM + any ROCm bitsandbytes wheel/source quirks.
5. **AMD GPU access** — confirm what hardware/ROCm version the hackathon provides (drives the pinned env).

---

## Sources (primary)

- Qwen2.5-Coder Technical Report — https://arxiv.org/abs/2409.12186
- Qwen2.5-Coder family blog — https://qwenlm.github.io/blog/qwen2.5-coder-family/
- StarCoder2 paper — https://arxiv.org/abs/2402.19173
- CVEfixes — https://github.com/secureIT-project/CVEfixes · https://arxiv.org/abs/2107.08760
- JavaVFC — https://arxiv.org/abs/2409.05576 · https://zenodo.org/records/13731781
- Vul4J — https://zenodo.org/records/6383527 · https://github.com/tuhh-softsec/vul4j
- MoreFixes — https://github.com/JafarAkhondali/Morefixes · https://zenodo.org/records/13983082
- AMD ROCm LoRA/TRL tutorial — https://rocm.docs.amd.com/projects/ai-developer-hub/en/v3.1/notebooks/fine_tune/fine_tuning_lora_qwen2vl.html
- AMD ROCm QLoRA tutorial — https://rocm.docs.amd.com/projects/ai-developer-hub/en/v4.0/notebooks/fine_tune/QLoRA_Llama-3.1.html
- AMD bitsandbytes-8bit blog — https://rocm.blogs.amd.com/artificial-intelligence/bnb-8bit/README.html
- bitsandbytes ROCm install — https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/docs/source/installation.mdx
