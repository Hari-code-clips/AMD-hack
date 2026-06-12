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


def _tokenize(example: Dict, tokenizer, max_len: int) -> Dict:
    # Prompt-only (no answer) -> used to find how many tokens to mask.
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
    full_ids = full_ids[:max_len]

    labels = list(full_ids)
    for i in range(min(len(prompt_ids), len(full_ids))):
        labels[i] = -100  # mask the prompt; learn only the fix

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def build_tokenized_dataset(pairs: List[Dict], tokenizer, max_len: int = 1024) -> Dataset:
    rows = [_tokenize(p, tokenizer, max_len) for p in pairs]
    return Dataset.from_list(rows)
