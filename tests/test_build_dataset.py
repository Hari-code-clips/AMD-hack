"""Tests for the prompt-masking / truncation logic in build_dataset.

The core invariant: training loss is computed ONLY on the target fix, and the
END of the target is NEVER silently truncated to fit max_len (the old bug).
Over-length or target-less examples are skipped, not corrupted.
"""
import pytest

from vulnfix.data.build_dataset import _mask_and_check, build_tokenized_dataset


def test_masks_prompt_keeps_target():
    # prompt is a strict prefix; the rest is the target the model must learn.
    row = _mask_and_check(prompt_ids=[1, 2, 3], full_ids=[1, 2, 3, 4, 5], max_len=10)
    assert row is not None
    assert row["input_ids"] == [1, 2, 3, 4, 5]
    assert row["labels"] == [-100, -100, -100, 4, 5]
    assert row["attention_mask"] == [1, 1, 1, 1, 1]


def test_overlength_is_skipped_not_truncated():
    # The OLD bug truncated full_ids[:max_len], cutting the target tail. Now we
    # skip the example entirely rather than train on a half-written fix.
    row = _mask_and_check(prompt_ids=[1, 2], full_ids=[1, 2, 3, 4, 5], max_len=4)
    assert row is None


def test_exact_max_len_is_kept():
    row = _mask_and_check(prompt_ids=[1, 2], full_ids=[1, 2, 3, 4], max_len=4)
    assert row is not None
    assert row["labels"] == [-100, -100, 3, 4]


def test_no_target_tokens_is_skipped():
    # prompt == full means there's nothing to learn; all labels would be -100.
    row = _mask_and_check(prompt_ids=[1, 2, 3], full_ids=[1, 2, 3], max_len=10)
    assert row is None


def test_non_prefix_prompt_is_skipped():
    # If the chat template's generation prompt is NOT a strict prefix of the
    # full sequence, masking by length would silently train on prompt tokens.
    # Skip loudly instead of mis-masking.
    row = _mask_and_check(prompt_ids=[1, 2, 9], full_ids=[1, 2, 3, 4, 5], max_len=10)
    assert row is None


class _OverlongTokenizer:
    """Fake tokenizer whose every sequence exceeds any sane max_len -> all skipped."""
    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return list(range(10_000))


def test_all_skipped_fails_fast_instead_of_empty_dataset():
    # If every example is dropped (e.g. max_seq_length too small), fail loudly —
    # not silently build a 0-example, schema-less dataset that no-ops training.
    pairs = [{"vulnerable": "a", "fixed": "b"}]
    with pytest.raises(ValueError):
        build_tokenized_dataset(pairs, _OverlongTokenizer(), max_len=8)
