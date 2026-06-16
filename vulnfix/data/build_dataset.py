"""Load vulnerable->fixed pairs and tokenize them into a training dataset.

Each input pair is a JSON object with keys:
    vulnerable   (str, required)  - the vulnerable Java code
    fixed        (str, required)  - the secure fixed code
    cwe          (str, optional)  - e.g. "CWE-89 (SQL Injection)"
    description  (str, optional)  - short human description
    explanation  (str, optional)  - rationale for the fix (part of the target)

Prompt tokens are masked (-100) so the loss is computed only on the fix.
"""
from __future__ import annotations

import json
from typing import List, Dict

from datasets import Dataset

from vulnfix.prompts import build_messages


def load_pairs(path: str) -> List[Dict]:
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def _mask_and_check(prompt_ids: List[int], full_ids: List[int], max_len: int):
    """Build a prompt-masked training row from prompt_ids and full_ids.

    Loss is computed only on the target fix (the prompt prefix is set to -100).
    Returns None — so the example is skipped, never silently corrupted — when:
      * the full sequence exceeds max_len (old bug: it truncated full_ids[:max_len],
        cutting the END of the target fix and training on a half-written patch);
      * the prompt is not a strict prefix of the full sequence (masking by length
        would otherwise train on prompt tokens);
      * there are no learnable target tokens left (all labels would be -100).
    """
    if len(full_ids) > max_len:
        return None  # skip-and-warn upstream; never truncate the target tail
    if full_ids[: len(prompt_ids)] != prompt_ids:
        return None  # generation prompt isn't a clean prefix -> can't mask safely
    labels = list(full_ids)
    for i in range(len(prompt_ids)):
        labels[i] = -100  # mask the prompt; learn only the fix
    if all(label == -100 for label in labels):
        return None  # nothing to learn
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def _tokenize(example: Dict, tokenizer, max_len: int):
    # Prompt-only (no answer) -> the prefix we mask out.
    prompt_messages = build_messages(
        example["vulnerable"], example.get("cwe"), example.get("description")
    )
    # Full sequence including the target fix.
    full_messages = build_messages(
        example["vulnerable"],
        example.get("cwe"),
        example.get("description"),
        example["fixed"],
        example.get("explanation"),
    )

    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages, add_generation_prompt=True, tokenize=True
    )
    full_ids = tokenizer.apply_chat_template(
        full_messages, add_generation_prompt=False, tokenize=True
    )
    return _mask_and_check(prompt_ids, full_ids, max_len)


def build_tokenized_dataset(pairs: List[Dict], tokenizer, max_len: int = 1024) -> Dataset:
    rows, skipped = [], 0
    for p in pairs:
        row = _tokenize(p, tokenizer, max_len)
        if row is None:
            skipped += 1
        else:
            rows.append(row)
    if skipped:
        print(f"[build_dataset] skipped {skipped}/{len(pairs)} examples "
              f"(over max_len={max_len}, unmaskable, or no target tokens)")
    if not rows:
        raise ValueError(
            f"build_tokenized_dataset produced 0 usable examples out of {len(pairs)} "
            f"(all over max_len={max_len}, unmaskable, or target-less) — refusing to "
            "build an empty, schema-less dataset that would no-op training")
    return Dataset.from_list(rows)
