"""Before/after evaluation: BASE model vs FINE-TUNED model, scored by Semgrep.

For each held-out vulnerable Java method we generate a fix from both the base
model and the fine-tuned model, then use Semgrep (vulnfix.eval.semgrep_scan) to
check whether each fix removes the vulnerability. The headline number is the
CWE-removal rate — base vs fine-tuned — the quantified win for the demo.

A case counts toward the rate only if Semgrep flags the original vulnerable code
for its CWE (otherwise it's "not measurable" and excluded — we never score a
silent miss as a success). For taint-based CWEs invisible to snippet-level
static analysis, Vul4J's executable PoV tests are the complementary ground truth.

    python -m vulnfix.evaluate --config config/train.yaml \\
        --eval-data data/holdout.jsonl --out outputs/eval_report.json
"""
from __future__ import annotations

import argparse
import json
import re

import yaml

from vulnfix.device import get_device, get_compute_dtype, describe_device
from vulnfix.infer import load_model, generate_fix
from vulnfix.data.build_dataset import load_pairs
from vulnfix.eval.semgrep_scan import scan_snippets, cwe_id

_CODE_BLOCK = re.compile(r"```(?:java)?\s*(.*?)```", re.S)


def extract_code(text: str) -> str:
    """Pull the ```java ...``` block from a model response so Semgrep scans code, not prose."""
    m = _CODE_BLOCK.search(text or "")
    return m.group(1).strip() if m else (text or "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-data", required=True)
    ap.add_argument("--limit", type=int, default=None, help="cap number of eval cases")
    ap.add_argument("--out", default="outputs/eval_report.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = get_device()
    dtype = get_compute_dtype(device)
    print(f"[eval] {describe_device()}")

    pairs = load_pairs(args.eval_data)
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"[eval] {len(pairs)} cases | base={cfg['model_id']} adapter={cfg['output_dir']}")

    base_tok, base = load_model(cfg["model_id"], None, device, dtype)
    ft_tok, ft = load_model(cfg["model_id"], cfg["output_dir"], device, dtype)

    # 1) generate a fix from each model for every case.
    results, snippets = [], []
    for i, p in enumerate(pairs):
        base_fix = generate_fix(base_tok, base, device, p["vulnerable"], p.get("cwe"), p.get("description"))
        ft_fix = generate_fix(ft_tok, ft, device, p["vulnerable"], p.get("cwe"), p.get("description"))
        results.append({
            "cwe": p.get("cwe"), "cve_id": p.get("cve_id"),
            "vulnerable": p["vulnerable"], "base_fix": base_fix, "finetuned_fix": ft_fix,
        })
        snippets += [
            (f"vuln_{i}", p["vulnerable"]),
            (f"base_{i}", extract_code(base_fix)),
            (f"ft_{i}", extract_code(ft_fix)),
        ]
        print(f"[eval] generated {i + 1}/{len(pairs)}")

    # 2) scan vulnerable + both fixes in a single Semgrep pass.
    print("[eval] scanning with Semgrep...")
    found = scan_snippets(snippets)

    # 3) score: removal counts only where the vulnerable original was flagged.
    measurable = base_removed = ft_removed = 0
    for i, r in enumerate(results):
        cwe = cwe_id(r["cwe"])
        vuln_hits = found.get(f"vuln_{i}", set())
        base_hits = found.get(f"base_{i}", set())
        ft_hits = found.get(f"ft_{i}", set())
        before = (cwe in vuln_hits) if cwe else bool(vuln_hits)
        r["measurable"] = before
        if before:
            measurable += 1
            r["base_removed"] = (cwe not in base_hits) if cwe else (not base_hits)
            r["finetuned_removed"] = (cwe not in ft_hits) if cwe else (not ft_hits)
            base_removed += int(r["base_removed"])
            ft_removed += int(r["finetuned_removed"])
        else:
            r["base_removed"] = r["finetuned_removed"] = None

    summary = {
        "cases": len(results),
        "measurable": measurable,
        "base_cwe_removed": base_removed,
        "finetuned_cwe_removed": ft_removed,
        "base_rate": (base_removed / measurable) if measurable else None,
        "finetuned_rate": (ft_removed / measurable) if measurable else None,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print(f"[eval] wrote {args.out}")
    print(f"[eval] summary: {summary}")
    if measurable:
        print(f"[eval] CWE-removed — base {base_removed}/{measurable} "
              f"({summary['base_rate']:.0%})  vs  fine-tuned {ft_removed}/{measurable} "
              f"({summary['finetuned_rate']:.0%})")


if __name__ == "__main__":
    main()
