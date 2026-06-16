"""LoRA fine-tune a code LLM to fix Java vulnerabilities.

Device-agnostic: runs on Apple Silicon (MPS) / CPU for the smoke test and on
AMD Instinct (ROCm) for the real run, with the same code. Uses transformers
Trainer + peft (stable API across versions) rather than a higher-level wrapper.

    python -m vulnfix.train --config config/smoke.yaml
"""
from __future__ import annotations

import argparse
import os

import yaml
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, get_peft_model

from vulnfix.device import get_device, get_compute_dtype, describe_device
from vulnfix.data.build_dataset import load_pairs, build_tokenized_dataset

# Qwen2.5-Coder / Llama-style attention + MLP projection modules.
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_lora_config(lora: dict) -> LoraConfig:
    """LoraConfig from the YAML `lora:` block. `use_rslora` rescales the adapter
    by alpha/sqrt(r) instead of alpha/r, so raising r doesn't silently shrink the
    update — opt-in (default off) to keep existing runs byte-identical."""
    return LoraConfig(
        r=lora.get("r", 16),
        lora_alpha=lora.get("alpha", 32),
        lora_dropout=lora.get("dropout", 0.05),
        use_rslora=lora.get("use_rslora", False),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)

    # Seed BEFORE building the model: this also seeds the LoRA A-matrix init,
    # which Trainer's own seed (set later) does not — so the demo delta is
    # attributable to the changes we make, not to RNG between runs.
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device = get_device()
    dtype = get_compute_dtype(device)
    print(f"[vulnfix] device: {describe_device()} | compute dtype: {dtype} | seed: {seed}")

    model_id = cfg["model_id"]
    print(f"[vulnfix] loading base model: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    model.to(device)
    model.config.use_cache = False  # required for training

    lora_config = build_lora_config(cfg.get("lora", {}))
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    pairs = load_pairs(cfg["data_path"])
    dataset = build_tokenized_dataset(pairs, tokenizer, cfg.get("max_seq_length", 1024))
    print(f"[vulnfix] training examples: {len(dataset)}")

    collator = DataCollatorForSeq2Seq(
        tokenizer, padding="longest", label_pad_token_id=-100
    )

    t = cfg.get("train", {})
    use_cuda = device.type == "cuda"
    targs = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=t.get("epochs", 3),
        per_device_train_batch_size=t.get("batch_size", 1),
        gradient_accumulation_steps=t.get("grad_accum", 1),
        learning_rate=float(t.get("lr", 2e-4)),
        logging_steps=t.get("logging_steps", 1),
        max_steps=t.get("max_steps", -1),
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        weight_decay=float(t.get("weight_decay", 0.0)),
        max_grad_norm=float(t.get("max_grad_norm", 1.0)),
        seed=seed,
        data_seed=seed,
        save_strategy="no",
        bf16=use_cuda,          # bf16 on AMD/CUDA; fp32 on MPS/CPU
        report_to=[],
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train()

    os.makedirs(cfg["output_dir"], exist_ok=True)
    model.save_pretrained(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print(f"[vulnfix] LoRA adapter saved -> {cfg['output_dir']}")


if __name__ == "__main__":
    main()
