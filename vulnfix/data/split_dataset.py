"""Combine the two data tiers and split into train / holdout.

  - GOLD  : vulnfix/data/sample_pairs.jsonl  (hand-verified textbook fixes)
  - SCALE : data/java_pairs.jsonl            (mined CVEfixes Java pairs)

All gold pairs go into TRAIN (our quality anchor). A random, seeded slice of the
mined pairs is held out for local before/after evaluation; the rest train.
(For rigorous scoring, Vul4J's executable tests are the ground-truth eval — this
holdout is the quick local proxy.)

    python -m vulnfix.data.split_dataset --holdout 120
"""
from __future__ import annotations

import argparse
import json
import random

GOLD = "vulnfix/data/sample_pairs.jsonl"
SCALE = "data/java_pairs.jsonl"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=120, help="num mined pairs held out for eval")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-out", default="data/train.jsonl")
    ap.add_argument("--holdout-out", default="data/holdout.jsonl")
    args = ap.parse_args()

    gold = _load(GOLD, "gold")
    scale = _load(SCALE, "mined")

    # Dedupe by (vulnerable, fixed); gold wins ties (inserted first).
    seen, deduped = set(), []
    for r in gold + scale:
        key = (r["vulnerable"].strip(), r["fixed"].strip())
        if key not in seen:
            seen.add(key)
            deduped.append(r)

    rng = random.Random(args.seed)
    mined = [r for r in deduped if r["source"] == "mined"]
    gold_rows = [r for r in deduped if r["source"] == "gold"]
    rng.shuffle(mined)

    holdout = mined[: args.holdout]
    train = gold_rows + mined[args.holdout:]
    rng.shuffle(train)

    for path, rows in [(args.train_out, train), (args.holdout_out, holdout)]:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    print(f"[split] gold={len(gold_rows)} mined={len(mined)} (deduped from {len(gold)+len(scale)})")
    print(f"[split] train={len(train)} -> {args.train_out}")
    print(f"[split] holdout={len(holdout)} -> {args.holdout_out}")


if __name__ == "__main__":
    main()
