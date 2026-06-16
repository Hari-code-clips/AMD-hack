"""Combine the two data tiers and split into train / holdout.

  - GOLD  : vulnfix/data/sample_pairs.jsonl  (hand-verified textbook fixes)
  - SCALE : data/java_pairs.jsonl            (mined CVEfixes Java pairs)

All gold pairs go into TRAIN (our quality anchor). The mined pairs are split so
that holdout measures GENERALIZATION, not memorization: the split is
CVE-DISJOINT (no CVE — hence no sibling method from the same patch commit —
appears in both sides), CWE-STRATIFIED (the measurable CWEs are represented),
and per-CVE CAPPED (no single mega-CVE dominates the holdout). Trivial
throws-only/whitespace mined pairs are dropped first (label noise). A hard
assertion fails the run loudly if any CVE or exact vulnerable string leaks
across the split.

(For rigorous scoring, Vul4J's executable tests are the ground-truth eval — this
holdout is the quick local proxy.)

    python -m vulnfix.data.split_dataset --holdout 120
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict

from vulnfix.data.build_java_dataset import is_trivial_diff

GOLD = "vulnfix/data/sample_pairs.jsonl"
SCALE = "data/java_pairs.jsonl"

# Snippet-level Semgrep can actually flag these, so they carry the headline
# metric — keep them represented in the holdout.
PRIORITY_CWES = ("CWE-611", "CWE-89", "CWE-502")
_CWE_RE = re.compile(r"CWE-(\d+)")


def cwe_key(label) -> str:
    """'CWE-89 (SQL Injection)' -> 'CWE-89'; missing/blank -> 'NULL'."""
    if not label:
        return "NULL"
    m = _CWE_RE.search(label)
    return f"CWE-{m.group(1)}" if m else "NULL"


def _load(path, source):
    rows = []
    try:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if o.get("vulnerable") and o.get("fixed"):
                o["source"] = source
                rows.append(o)
    except FileNotFoundError:
        print(f"[split] warning: {path} not found, skipping")
    return rows


def dedupe(rows):
    """Drop exact (vulnerable, fixed) duplicates; earlier rows win (gold first)."""
    seen, out = set(), []
    for r in rows:
        key = (r["vulnerable"].strip(), r["fixed"].strip())
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def stratified_cve_split(mined, gold, holdout_target=120, per_cve_cap=15,
                         priority_cwes=PRIORITY_CWES, seed=42):
    """Split mined rows into (train, holdout) with a CVE-disjoint, CWE-stratified,
    per-CVE-capped holdout. Gold always joins train. A held-out CVE contributes
    at most `per_cve_cap` rows to holdout; its remaining rows are DROPPED (not
    trained) to keep the split CVE-disjoint.

    Measurable (priority) CWEs are filled FIRST to a per-CWE floor — they carry
    the headline metric, so a few small CVEs in those classes must not get them
    starved to a token row by big non-priority CVEs. The remaining budget is then
    spread round-robin across the other CWEs for diversity. Mined rows lacking a
    cve_id can't be CVE-disjoint-checked, so they go wholesale to train (never
    holdout) rather than collapsing into one pseudo-CVE and being mass-dropped."""
    no_cve = [r for r in mined if not r.get("cve_id")]
    by_cve = defaultdict(list)
    for r in mined:
        if r.get("cve_id"):
            by_cve[r["cve_id"]].append(r)

    # Each CVE's dominant CWE (CVEfixes maps a CVE to one CWE, but be robust).
    cve_cwe = {cve: Counter(cwe_key(r.get("cwe")) for r in rows).most_common(1)[0][0]
               for cve, rows in by_cve.items()}
    cwe_to_cves = defaultdict(list)
    for cve, cwe in cve_cwe.items():
        cwe_to_cves[cwe].append(cve)

    present = set(cwe_to_cves)
    prio = [c for c in priority_cwes if c in present]
    others = sorted(c for c in present if c not in prio)

    # Priority buckets: prefer CVEs that fit UNDER the cap, largest first — most
    # measurable rows per held-out CVE with zero wasted (dropped) rows. Other
    # buckets: prefer SMALL CVEs so big, signal-rich CVEs stay in training.
    def large_under_cap(cv):
        n = len(by_cve[cv])
        return (n > per_cve_cap, -min(n, per_cve_cap), str(cv))

    for c in prio:
        cwe_to_cves[c].sort(key=large_under_cap)
    for c in others:
        cwe_to_cves[c].sort(key=lambda cv: (len(by_cve[cv]), str(cv)))

    holdout, holdout_cves = [], set()
    pointer = defaultdict(int)
    contributed = Counter()

    def take_one(c, max_rows) -> int:
        """Add the next CVE of CWE `c` to holdout, capped at min(per_cve_cap, max_rows).
        Returns rows added (0 if the bucket is exhausted or there is no budget)."""
        cves = cwe_to_cves[c]
        if max_rows <= 0 or pointer[c] >= len(cves):
            return 0
        cve = cves[pointer[c]]
        pointer[c] += 1
        n = min(per_cve_cap, max_rows, len(by_cve[cve]))
        holdout.extend(by_cve[cve][:n])
        holdout_cves.add(cve)
        contributed[c] += n
        return n

    # Phase 1: round-robin the measurable CWEs to a bounded per-CWE floor, so no
    # single priority CWE can monopolize the budget and starve the others to zero.
    floor = max(1, min(per_cve_cap, holdout_target // max(len(prio), 1)))
    progressed = True
    while progressed and len(holdout) < holdout_target:
        progressed = False
        for c in prio:
            if contributed[c] >= floor or len(holdout) >= holdout_target:
                continue
            room = min(floor - contributed[c], holdout_target - len(holdout))
            if take_one(c, room) > 0:
                progressed = True

    # Phase 2: round-robin the rest (others first for diversity) to the target,
    # bounding each take to the remaining budget so holdout never overshoots.
    pool = others + prio
    progressed = True
    while progressed and len(holdout) < holdout_target:
        progressed = False
        for c in pool:
            if len(holdout) >= holdout_target:
                break
            if take_one(c, holdout_target - len(holdout)) > 0:
                progressed = True

    train = list(gold) + list(no_cve) + [r for cve, rows in by_cve.items()
                                         if cve not in holdout_cves for r in rows]
    random.Random(seed).shuffle(train)
    return train, holdout


def assert_disjoint(train, holdout):
    """Fail loudly if any CVE id or exact vulnerable string appears on both sides."""
    tr_cves = {r.get("cve_id") for r in train if r.get("cve_id")}
    ho_cves = {r.get("cve_id") for r in holdout if r.get("cve_id")}
    shared = tr_cves & ho_cves
    assert not shared, f"CVE leakage across split: {sorted(shared)[:10]} ..."
    tr_vuln = {r["vulnerable"].strip() for r in train}
    overlap = [r for r in holdout if r["vulnerable"].strip() in tr_vuln]
    assert not overlap, f"{len(overlap)} holdout vulnerable strings also appear in train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=120, help="approx num mined pairs held out for eval")
    ap.add_argument("--per-cve-cap", type=int, default=15, help="max rows a single CVE adds to holdout")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-trivial-diffs", action="store_true",
                    help="keep throws-only/whitespace-only mined pairs (default: drop)")
    ap.add_argument("--train-out", default="data/train.jsonl")
    ap.add_argument("--holdout-out", default="data/holdout.jsonl")
    args = ap.parse_args()

    gold = _load(GOLD, "gold")
    scale = _load(SCALE, "mined")

    deduped = dedupe(gold + scale)
    gold_rows = [r for r in deduped if r["source"] == "gold"]
    mined = [r for r in deduped if r["source"] == "mined"]

    if not args.keep_trivial_diffs:
        before = len(mined)
        mined = [r for r in mined if not is_trivial_diff(r["vulnerable"], r["fixed"])]
        print(f"[split] dropped {before - len(mined)} trivial (throws-only/whitespace) mined pairs")

    train, holdout = stratified_cve_split(
        mined, gold_rows, holdout_target=args.holdout,
        per_cve_cap=args.per_cve_cap, seed=args.seed,
    )
    assert_disjoint(train, holdout)  # never ship a leaked split

    for path, rows in [(args.train_out, train), (args.holdout_out, holdout)]:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    hist = Counter(cwe_key(r.get("cwe")) for r in holdout)
    print(f"[split] gold={len(gold_rows)} mined(kept)={len(mined)} (deduped from {len(gold)+len(scale)})")
    print(f"[split] train={len(train)} -> {args.train_out}")
    print(f"[split] holdout={len(holdout)} ({len(set(r.get('cve_id') for r in holdout))} CVEs) -> {args.holdout_out}")
    print(f"[split] holdout CWE histogram: {dict(hist.most_common())}")
    print("[split] OK: train/holdout are CVE-disjoint")


if __name__ == "__main__":
    main()
