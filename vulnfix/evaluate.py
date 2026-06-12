"""Before/after evaluation harness.

Generates fixes from the BASE model and the FINE-TUNED model over a held-out
eval set and writes a side-by-side report. The headline metric — "did the patch
remove the CWE?" — is computed by static-analysis / executable-test hooks that
are stubbed here (see TODO) and wired up in the eval phase. For now this gives
the qualitative side-by-side plus a place to attach the quantitative scores.

    python -m vulnfix.evaluate --config config/smoke.yaml \\
        --eval-data vulnfix/data/sample_pairs.jsonl --out outputs/eval_report.json
"""
from __future__ import annotations

import argparse
import json

import yaml

from vulnfix.device import get_device, get_compute_dtype, describe_device
from vulnfix.infer import load_model, generate_fix
from vulnfix.data.build_dataset import load_pairs


def cwe_removed(code: str, cwe: str | None) -> bool | None:
    """TODO: run CodeQL/Semgrep on `code` and return whether the CWE alert is
    gone. Returns None until wired up. For Vul4J cases this is replaced by
    running the Proof-of-Vulnerability tests against the patched project."""
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--out", default="outputs/eval_report.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = get_device()
    dtype = get_compute_dtype(device)
    print(f"[vulnfix] {describe_device()}")

    pairs = load_pairs(args.eval_data)
    base_tok, base = load_model(cfg["model_id"], None, device, dtype)
    ft_tok, ft = load_model(cfg["model_id"], cfg["output_dir"], device, dtype)

    report = []
    base_score = ft_score = scored = 0
    for p in pairs:
        base_fix = generate_fix(base_tok, base, device, p["vulnerable"], p.get("cwe"), p.get("description"))
        ft_fix = generate_fix(ft_tok, ft, device, p["vulnerable"], p.get("cwe"), p.get("description"))
        b = cwe_removed(base_fix, p.get("cwe"))
        f = cwe_removed(ft_fix, p.get("cwe"))
        if b is not None and f is not None:
            scored += 1
            base_score += int(b)
            ft_score += int(f)
        report.append({
            "cwe": p.get("cwe"),
            "vulnerable": p["vulnerable"],
            "reference_fix": p.get("fixed"),
            "base_fix": base_fix,
            "finetuned_fix": ft_fix,
            "base_cwe_removed": b,
            "finetuned_cwe_removed": f,
        })

    summary = {
        "cases": len(report),
        "scored": scored,
        "base_cwe_removed_rate": (base_score / scored) if scored else None,
        "finetuned_cwe_removed_rate": (ft_score / scored) if scored else None,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "results": report}, fh, indent=2)
    print(f"[vulnfix] wrote {args.out}")
    print(f"[vulnfix] summary: {summary}")


if __name__ == "__main__":
    main()
