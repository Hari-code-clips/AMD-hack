"""Score base-vs-fine-tuned fixes into the headline CWE-removal table.

Pure (no torch / no Semgrep subprocess) so it is unit-testable. Given the
per-case Semgrep findings and the extracted fix code, it produces:

  * a STRICT per-CWE table over cases that carry a real CWE label — the headline;
  * a separate ANY-FINDING block over null-CWE cases (a weaker criterion that
    must never silently inflate the headline);
  * a validity tally — a fix counts as "removed" only if Semgrep clears the CWE
    AND the fix is valid Java (so empty/prose/truncated/gutted output that
    trivially has "no finding" is not miscredited as a fix).

A case counts toward a rate only if Semgrep flagged the ORIGINAL vulnerable code
(otherwise removal is not measurable and the case is excluded).
"""
from __future__ import annotations

from collections import defaultdict

from vulnfix.eval.semgrep_scan import cwe_id
from vulnfix.eval.validity import is_valid_java


def _rate(num, denom):
    return (num / denom) if denom else None


def score_results(cases, found, is_valid=is_valid_java):
    """cases: list of dicts with keys `cwe` (label or None), `base_code`, `ft_code`.
    found: {f"vuln_{i}"/"base_{i}"/"ft_{i}" -> set(cwe ids)}.
    Returns (summary, per_case_verdicts)."""
    strict = {"measurable": 0, "base_removed": 0, "ft_removed": 0}
    per_cwe = defaultdict(lambda: {"measurable": 0, "base_removed": 0, "ft_removed": 0})
    anyf = {"measurable": 0, "base_removed": 0, "ft_removed": 0}
    base_invalid = ft_invalid = 0          # invalid outputs overall
    base_gated_out = ft_gated_out = 0      # invalids that actually flipped a would-be removal
    verdicts = []

    for i, c in enumerate(cases):
        cwe = cwe_id(c.get("cwe"))
        vuln_hits = found.get(f"vuln_{i}", set())
        base_hits = found.get(f"base_{i}", set())
        ft_hits = found.get(f"ft_{i}", set())

        base_valid = is_valid(c.get("base_code", ""))
        ft_valid = is_valid(c.get("ft_code", ""))
        base_invalid += int(not base_valid)
        ft_invalid += int(not ft_valid)

        v = {"index": i, "cwe": cwe, "base_valid": base_valid, "ft_valid": ft_valid,
             "vuln_hits": sorted(vuln_hits), "base_hits": sorted(base_hits),
             "ft_hits": sorted(ft_hits)}

        if cwe:  # ---- strict headline path ----
            before = cwe in vuln_hits
            v["measurable"] = before
            if before:
                base_cleared, ft_cleared = cwe not in base_hits, cwe not in ft_hits
                base_removed = base_cleared and base_valid
                ft_removed = ft_cleared and ft_valid
                base_gated_out += int(base_cleared and not base_valid)
                ft_gated_out += int(ft_cleared and not ft_valid)
                strict["measurable"] += 1
                strict["base_removed"] += int(base_removed)
                strict["ft_removed"] += int(ft_removed)
                per_cwe[cwe]["measurable"] += 1
                per_cwe[cwe]["base_removed"] += int(base_removed)
                per_cwe[cwe]["ft_removed"] += int(ft_removed)
                v["base_removed"], v["ft_removed"] = base_removed, ft_removed
        else:  # ---- null-CWE: loose any-finding fallback, off the headline ----
            before = bool(vuln_hits)
            v["measurable"] = before
            v["criterion"] = "any_finding"
            if before:
                base_cleared, ft_cleared = not base_hits, not ft_hits
                base_removed = base_cleared and base_valid
                ft_removed = ft_cleared and ft_valid
                base_gated_out += int(base_cleared and not base_valid)
                ft_gated_out += int(ft_cleared and not ft_valid)
                anyf["measurable"] += 1
                anyf["base_removed"] += int(base_removed)
                anyf["ft_removed"] += int(ft_removed)
                v["base_removed"], v["ft_removed"] = base_removed, ft_removed
        verdicts.append(v)

    summary = {
        "cases": len(cases),
        "strict": {
            **strict,
            "base_rate": _rate(strict["base_removed"], strict["measurable"]),
            "ft_rate": _rate(strict["ft_removed"], strict["measurable"]),
            "per_cwe": {k: dict(v) for k, v in sorted(per_cwe.items())},
        },
        "any_finding": {
            **anyf,
            "base_rate": _rate(anyf["base_removed"], anyf["measurable"]),
            "ft_rate": _rate(anyf["ft_removed"], anyf["measurable"]),
        },
        "validity": {
            "base_invalid": base_invalid, "ft_invalid": ft_invalid,
            "base_gated_out": base_gated_out, "ft_gated_out": ft_gated_out,
        },
    }
    return summary, verdicts
