"""Semgrep-based CWE scanner — the engine behind the before/after metric.

Given Java snippets, run Semgrep's security rules and report which CWEs each
snippet triggers. The headline eval metric is:

    "fix removed the CWE"  ==  the vulnerable code triggers the CWE
                               AND the fixed code does not.

Pairs whose vulnerable version Semgrep never flags are "not measurable" by this
tool and are excluded from the rate (reported separately) — we never count a
silent miss as a success.

Runs Semgrep ONCE over a temp directory of snippets (fast) instead of per call.

    python -m vulnfix.eval.semgrep_scan        # validate the scorer on gold pairs
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile

# Registry rule packs covering our target Java CWEs (SQLi, XXE, path traversal,
# command injection, crypto, deserialization, SSRF, ...). Fetched once + cached.
SEMGREP_CONFIGS = ["p/java", "p/owasp-top-ten", "p/security-audit", "p/cwe-top-25"]
CWE_RE = re.compile(r"CWE-(\d+)")
_TYPE_DECL_RE = re.compile(r"^\s*(?:public\s+|final\s+|abstract\s+)*\s*(?:class|interface|enum)\b")


def cwe_ids(value) -> set[str]:
    """Extract {'CWE-89', ...} from a string or list (Semgrep metadata.cwe)."""
    if value is None:
        return set()
    if isinstance(value, list):
        value = " ".join(map(str, value))
    return {f"CWE-{m}" for m in CWE_RE.findall(str(value))}


def cwe_id(label: str | None) -> str | None:
    """'CWE-89 (SQL Injection)' -> 'CWE-89'."""
    if not label:
        return None
    m = CWE_RE.search(label)
    return f"CWE-{m.group(1)}" if m else None


# Common imports so Semgrep's TYPE-AWARE rules (crypto, random, TLS, XML, ...)
# can resolve types in bare method snippets that ship no imports of their own.
_COMMON_IMPORTS = (
    "import java.util.*; import java.util.regex.*; import java.io.*; import java.nio.file.*;\n"
    "import java.sql.*; import java.net.*; import java.security.*; import java.security.spec.*;\n"
    "import java.security.cert.*; import javax.crypto.*; import javax.crypto.spec.*;\n"
    "import javax.net.ssl.*; import javax.xml.parsers.*; import org.xml.sax.*;\n"
)


def _wrap(code: str, i: int) -> str:
    """Make a bare method/field snippet into a parseable, type-resolvable Java file."""
    code = code.strip()
    if _TYPE_DECL_RE.match(code):
        return code + "\n"
    return f"{_COMMON_IMPORTS}class Snippet{i} {{\n{code}\n}}\n"


def _default_bin() -> str:
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    venv = os.path.join(here, ".venv", "bin", "semgrep")
    return venv if os.path.exists(venv) else "semgrep"


def scan_snippets(snippets, configs=None, semgrep_bin=None, timeout=900) -> dict:
    """snippets: list of (key, code). Returns {key: set(cwe_ids found)}."""
    configs = configs or SEMGREP_CONFIGS
    semgrep_bin = semgrep_bin or _default_bin()
    results = {key: set() for key, _ in snippets}
    with tempfile.TemporaryDirectory() as d:
        keymap = {}
        for i, (key, code) in enumerate(snippets):
            fname = f"S{i}.java"
            keymap[fname] = key
            with open(os.path.join(d, fname), "w", encoding="utf-8") as f:
                f.write(_wrap(code, i))
        cmd = [semgrep_bin, "scan", "--json", "--quiet", "--no-git-ignore", "--metrics=off"]
        for c in configs:
            cmd += ["--config", c]
        cmd.append(d)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        try:
            data = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError:
            data = {}
        for finding in data.get("results", []):
            key = keymap.get(os.path.basename(finding.get("path", "")))
            if key is None:
                continue
            meta = (finding.get("extra") or {}).get("metadata") or {}
            results[key] |= cwe_ids(meta.get("cwe"))
    return results


def score_pairs(pairs) -> dict:
    """pairs: list of dicts with vulnerable/fixed/cwe. Returns summary + per-pair verdicts.

    Verdict per pair (only counts toward the rate when measurable):
      removed          - vulnerable flagged for its CWE, fixed clean   (the win)
      not_fixed        - both vulnerable and fixed flagged             (fix didn't help)
      not_measurable   - vulnerable not flagged for its CWE            (excluded)
    """
    snippets = []
    for i, p in enumerate(pairs):
        snippets.append((f"vuln_{i}", p["vulnerable"]))
        snippets.append((f"fix_{i}", p["fixed"]))
    found = scan_snippets(snippets)

    verdicts = []
    # Strict: matched on the pair's own CWE id. Any: any security finding at all.
    removed = not_fixed = measurable = 0
    any_removed = any_not_fixed = any_measurable = 0
    for i, p in enumerate(pairs):
        cwe = cwe_id(p.get("cwe"))
        vuln_hits = found.get(f"vuln_{i}", set())
        fix_hits = found.get(f"fix_{i}", set())

        # --- strict: the pair's specific CWE ---
        before = (cwe in vuln_hits) if cwe else bool(vuln_hits)
        after = (cwe in fix_hits) if cwe else bool(fix_hits)
        if before:
            measurable += 1
            verdict = "removed" if not after else "not_fixed"
            removed += int(not after)
            not_fixed += int(after)
        else:
            verdict = "not_measurable"

        # --- any: did the fix clear the security findings the vuln had? ---
        if vuln_hits:
            any_measurable += 1
            if not fix_hits:
                any_removed += 1
            else:
                any_not_fixed += 1

        verdicts.append({
            "cwe": cwe, "verdict": verdict,
            "vuln_hits": sorted(vuln_hits), "fix_hits": sorted(fix_hits),
        })
    return {
        "summary": {
            "pairs": len(pairs),
            "measurable": measurable,
            "removed": removed,
            "not_fixed": not_fixed,
            "cwe_removed_rate": (removed / measurable) if measurable else None,
            "any_measurable": any_measurable,
            "any_removed": any_removed,
            "any_removed_rate": (any_removed / any_measurable) if any_measurable else None,
        },
        "verdicts": verdicts,
    }


def _validate_on_gold():
    """Sanity-check the scorer on the 8 gold pairs (correct fixes -> expect 'removed')."""
    import json as _json
    path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_pairs.jsonl")
    pairs = [_json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    print(f"Scanning {len(pairs)} gold pairs with Semgrep ({', '.join(SEMGREP_CONFIGS)})...")
    out = score_pairs(pairs)
    print("\n CWE        verdict          vuln_hits / fix_hits")
    print(" " + "-" * 70)
    for p, v in zip(pairs, out["verdicts"]):
        print(f" {str(v['cwe'] or '?'):10s} {v['verdict']:15s}  {v['vuln_hits']} / {v['fix_hits']}")
    s = out["summary"]
    print("\n summary:", s)
    if s["cwe_removed_rate"] is not None:
        print(f" strict CWE-removed rate: {s['cwe_removed_rate']:.0%} "
              f"({s['removed']}/{s['measurable']} measurable by exact CWE)")
    if s["any_removed_rate"] is not None:
        print(f" any-finding removed rate: {s['any_removed_rate']:.0%} "
              f"({s['any_removed']}/{s['any_measurable']} measurable by any finding)")


if __name__ == "__main__":
    _validate_on_gold()
