"""vulnfix — Vulnerability-Aware Java Model (TCS x AMD hackathon, FINETUNING_001).

Fine-tune an open-source code LLM (Qwen2.5-Coder) to fix Java security
vulnerabilities better than prompt-only baselines. Develop locally on Apple
Silicon; run the heavy fine-tune on AMD Instinct via ROCm. The same code runs
on both — see vulnfix.device for how.
"""

__version__ = "0.1.0"
