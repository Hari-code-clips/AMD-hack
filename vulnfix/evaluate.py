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
from vulnfix.eval.semgrep_scan import scan_snippets
from vulnfix.eval.score import score_results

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
    results, snippets, cases = [], [], []
    for i, p in enumerate(pairs):
        base_fix = generate_fix(base_tok, base, device, p["vulnerable"], p.get("cwe"), p.get("description"))
        ft_fix = generate_fix(ft_tok, ft, device, p["vulnerable"], p.get("cwe"), p.get("description"))
        base_code, ft_code = extract_code(base_fix), extract_code(ft_fix)
        results.append({
            "cwe": p.get("cwe"), "cve_id": p.get("cve_id"),
            "vulnerable": p["vulnerable"], "base_fix": base_fix, "finetuned_fix": ft_fix,
        })
        cases.append({"cwe": p.get("cwe"), "base_code": base_code, "ft_code": ft_code})
        snippets += [
            (f"vuln_{i}", p["vulnerable"]),
            (f"base_{i}", base_code),
            (f"ft_{i}", ft_code),
        ]
        print(f"[eval] generated {i + 1}/{len(pairs)}")

    # 2) scan vulnerable + both fixes in a single Semgrep pass.
    print("[eval] scanning with Semgrep...")
    found = scan_snippets(snippets)

    # 3) score: strict per-CWE headline + null-CWE fallback + validity gate.
    summary, verdicts = score_results(cases, found)
    for r, v in zip(results, verdicts):
        r.update({k: v[k] for k in
                  ("measurable", "base_removed", "ft_removed", "base_valid", "ft_valid")
                  if k in v})

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "verdicts": verdicts, "results": results}, f, indent=2)
    print(f"[eval] wrote {args.out}")

    s = summary["strict"]
    if s["measurable"]:
        print(f"[eval] STRICT CWE-removed (valid fixes only) — base "
              f"{s['base_removed']}/{s['measurable']} ({s['base_rate']:.0%})  vs  "
              f"fine-tuned {s['ft_removed']}/{s['measurable']} ({s['ft_rate']:.0%})")
        print("[eval] per-CWE (measurable | base→ft removed):")
        for cwe, t in s["per_cwe"].items():
            flag = "  *small-n*" if t["measurable"] < 5 else ""
            print(f"         {cwe:10s} n={t['measurable']:<3d} "
                  f"{t['base_removed']}→{t['ft_removed']}{flag}")
    else:
        print("[eval] no strictly-measurable cases (Semgrep flagged 0 originals by their CWE)")
    a = summary["any_finding"]
    if a["measurable"]:
        print(f"[eval] (null-CWE any-finding fallback, NOT in headline) — base "
              f"{a['base_removed']}/{a['measurable']}  vs  ft {a['ft_removed']}/{a['measurable']}")
    val = summary["validity"]
    print(f"[eval] invalid outputs overall — base {val['base_invalid']}, fine-tuned {val['ft_invalid']} "
          f"(of which gated out a would-be removal — base {val['base_gated_out']}, "
          f"fine-tuned {val['ft_gated_out']})")


if __name__ == "__main__":
    main()
