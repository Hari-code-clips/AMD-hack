"""Build real Java vulnerable->fixed instruction pairs from CVEfixes.

Source: starsofchance/CVEfixes_v1.0.8 (HuggingFace mirror of CVEfixes v1.0.8).
We extract METHOD-LEVEL pairs: each changed Java method appears twice in
`method_changes` — once as the vulnerable version (before_change=True) and once
as the fixed version (before_change=False). We pair them by signature, attach
the CVE's CWE + description as the "vulnerability report", and emit JSONL in the
same format as sample_pairs.jsonl.

    python -m vulnfix.data.build_java_dataset --limit 3000      # quick sample
    python -m vulnfix.data.build_java_dataset --out data/java_pairs.jsonl   # full

Output rows: {cwe, description, vulnerable, fixed, cve_id, method}
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import requests

# A "trivial" diff changes only `throws` clauses and/or whitespace — i.e. the
# fix teaches nothing about the CWE. Mining flags any before!=after method in a
# CVE commit as a vuln->fix pair, so refactor noise (e.g. 262/300 of one CWE-502
# mega-CVE were throws-only edits) sneaks in and dilutes the security signal.
# \b anchors the keyword so identifiers like `throwsOnError` aren't eaten. This
# is a lexer-free heuristic: a free-standing `throws` inside a string literal or
# comment would still be stripped — acceptable, it only risks dropping a pair
# whose sole diff lives in such text, not corrupting kept data.
_THROWS_RE = re.compile(r"\bthrows\b[^{;]*")


def normalize_for_triviality(code: str) -> str:
    """Strip throws clauses and collapse whitespace so 'cosmetic-only' diffs compare equal."""
    code = _THROWS_RE.sub("", code or "")
    return re.sub(r"\s+", " ", code).strip()


def is_trivial_diff(before: str, after: str) -> bool:
    """True if before/after differ only in throws clauses and/or whitespace."""
    return normalize_for_triviality(before) == normalize_for_triviality(after)

# The HF `datasets`/pyarrow JSON reader overflows int32 block_size on the huge
# multi-GB CVEfixes files, so we stream the raw JSONL over HTTP line-by-line and
# parse with plain json.loads (no block-size limit), stopping early when we have
# enough pairs — we never download the full multi-GB files.
DATASET = "starsofchance/CVEfixes_v1.0.8"
RESOLVE = "https://huggingface.co/datasets/" + DATASET + "/resolve/main/{fname}"
SPLIT_FILES = {
    "train": ["training_set_part1.jsonl", "training_set_part2.jsonl"],
    "validation": ["validation_data.jsonl"],
    "test": ["test_data.jsonl"],
}
MAX_LINE_BYTES = 20_000_000  # skip pathological giant records (huge whole-file commits)
SKIP_CWES = {"NVD-CWE-noinfo", "NVD-CWE-Other", None, ""}


def _iter_rows(split: str):
    """Stream rows of a split's JSONL file(s) over HTTP, one JSON object per line."""
    for fname in SPLIT_FILES.get(split, SPLIT_FILES["train"]):
        url = RESOLVE.format(fname=fname)
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            buf = b""
            for chunk in r.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if line and len(line) <= MAX_LINE_BYTES:
                        try:
                            yield json.loads(line.decode("utf-8"))
                        except Exception:
                            pass
            line = buf.strip()
            if line and len(line) <= MAX_LINE_BYTES:
                try:
                    yield json.loads(line.decode("utf-8"))
                except Exception:
                    pass


def _as_list(v):
    """fixes_info / cwe_info / description may arrive as JSON strings or lists."""
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return []
    return v or []


def _english_description(row) -> str:
    desc = _as_list(row.get("description"))
    for d in desc:
        if isinstance(d, dict) and d.get("lang") == "en":
            return (d.get("value") or "").strip()
    if desc and isinstance(desc[0], dict):
        return (desc[0].get("value") or "").strip()
    return ""


def _primary_cwe(row) -> str | None:
    for c in _as_list(row.get("cwe_info")):
        cid = c.get("cwe_id")
        if cid not in SKIP_CWES:
            name = c.get("cwe_name") or ""
            return f"{cid} ({name})".strip() if name else cid
    return None


def _is_before(m) -> bool:
    # before_change arrives as the STRING "True"/"False" in this mirror.
    return str(m.get("before_change")).strip().lower() == "true"


def _method_pairs(file_change):
    """Return [(vulnerable_code, fixed_code, method_name)] for changed Java methods.

    Pairs the before/after versions of each changed method. Matches by exact
    signature first (in-place edits), then falls back to an unambiguous match by
    method name (handles fixes that also change the signature, e.g. a parameter
    type). Methods that are pure additions/deletions or ambiguous are skipped.
    """
    befores, afters = [], []  # each: [sig, name, code, used]
    for m in file_change.get("method_changes") or []:
        code = (m.get("code") or "").strip()
        if not code:
            continue
        sig = m.get("signature") or m.get("name") or ""
        name = m.get("name") or sig
        (befores if _is_before(m) else afters).append([sig, name, code, False])

    out = []
    # Pass 1: exact signature match.
    for b in befores:
        for a in afters:
            if not a[3] and a[0] == b[0]:
                a[3] = b[3] = True
                if b[2] != a[2]:
                    out.append((b[2], a[2], b[1]))
                break
    # Pass 2: unambiguous (1-to-1) name match among leftovers.
    lb, la = defaultdict(list), defaultdict(list)
    for b in befores:
        if not b[3]:
            lb[b[1]].append(b)
    for a in afters:
        if not a[3]:
            la[a[1]].append(a)
    for name, bs in lb.items():
        as_ = la.get(name, [])
        if len(bs) == 1 and len(as_) == 1 and bs[0][2] != as_[0][2]:
            out.append((bs[0][2], as_[0][2], name))
    return out


def build(limit: int | None, max_chars: int, out_path: str, split: str,
          target_pairs: int | None = None, drop_trivial: bool = True):
    seen: set[int] = set()
    rows = []
    cwe_counter: Counter = Counter()
    n_cve = n_java_files = n_trivial = 0

    for i, row in enumerate(_iter_rows(split)):
        if limit and i >= limit:
            break
        if target_pairs and len(rows) >= target_pairs:
            break
        cwe = _primary_cwe(row)
        description = _english_description(row)
        cve_id = row.get("cve_id")
        for fix in _as_list(row.get("fixes_info")):
            cd = fix.get("commit_details") or {}
            for fc in (cd.get("file_changes") or []):
                if fc.get("programming_language") != "Java":
                    continue
                n_java_files += 1
                for before, after, method in _method_pairs(fc):
                    if len(before) > max_chars or len(after) > max_chars:
                        continue
                    if drop_trivial and is_trivial_diff(before, after):
                        n_trivial += 1
                        continue
                    key = hash((before, after))
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append({
                        "cwe": cwe,
                        "description": description,
                        "vulnerable": before,
                        "fixed": after,
                        "cve_id": cve_id,
                        "method": method,
                    })
                    if cwe:
                        cwe_counter[cwe.split(" (")[0]] += 1
        n_cve = i + 1

    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    print(f"[build] scanned {n_cve} CVEs, {n_java_files} Java file-changes")
    if drop_trivial:
        print(f"[build] dropped {n_trivial} trivial (throws-only/whitespace) diffs")
    print(f"[build] wrote {len(rows)} method-level Java pairs -> {out_path}")
    print(f"[build] with-CWE: {sum(cwe_counter.values())} | distinct CWEs: {len(cwe_counter)}")
    print("[build] top CWEs:")
    for cwe, n in cwe_counter.most_common(12):
        print(f"         {n:5d}  {cwe}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max CVEs to scan (omit = all)")
    ap.add_argument("--target-pairs", type=int, default=None, help="stop once this many pairs collected")
    ap.add_argument("--max-chars", type=int, default=4000, help="drop methods longer than this")
    ap.add_argument("--out", default="data/java_pairs.jsonl")
    ap.add_argument("--split", default="train")
    ap.add_argument("--keep-trivial-diffs", action="store_true",
                    help="keep throws-only/whitespace-only pairs (default: drop them)")
    args = ap.parse_args()
    build(args.limit, args.max_chars, args.out, args.split, args.target_pairs,
          drop_trivial=not args.keep_trivial_diffs)


if __name__ == "__main__":
    main()
