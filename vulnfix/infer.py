"""Generate a Java fix from a base or fine-tuned model.

Modes:
  --demo                 run held-out cases through BASE vs FINE-TUNED side by side
  --input file.java      fix a single file (reads stdin if omitted)

    python -m vulnfix.infer --config config/smoke.yaml --demo
    python -m vulnfix.infer --model Qwen/Qwen2.5-Coder-0.5B-Instruct --input bug.java --cwe "CWE-89"
"""
from __future__ import annotations

import argparse
import sys

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from vulnfix.device import get_device, get_compute_dtype, describe_device
from vulnfix.prompts import build_messages

# Held-out cases NOT in sample_pairs.jsonl — tests generalization in the demo.
DEMO_CASES = [
    {
        "cwe": "CWE-89 (SQL Injection)",
        "description": "User input concatenated into an UPDATE statement.",
        "vulnerable": '''public void rename(int id, String name) throws SQLException {
    Statement st = conn.createStatement();
    st.executeUpdate("UPDATE users SET name = '" + name + "' WHERE id = " + id);
}''',
    },
    {
        "cwe": "CWE-611 (XXE)",
        "description": "SAXParserFactory created with default (unsafe) settings.",
        "vulnerable": '''public void handle(InputStream in, DefaultHandler h) throws Exception {
    SAXParserFactory spf = SAXParserFactory.newInstance();
    SAXParser parser = spf.newSAXParser();
    parser.parse(in, h);
}''',
    },
]


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(model_id: str, adapter: str | None, device, dtype):
    tokenizer = AutoTokenizer.from_pretrained(adapter or model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    # We decode greedily; clear sampling-only params so they don't emit warnings.
    for k in ("temperature", "top_p", "top_k"):
        if hasattr(model.generation_config, k):
            setattr(model.generation_config, k, None)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.to(device)
    model.eval()
    return tokenizer, model


def generate_fix(tokenizer, model, device, vulnerable, cwe=None, description=None,
                 max_new_tokens=512):
    messages = build_messages(vulnerable, cwe, description)
    enc = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # deterministic -> demonstrates consistency
            repetition_penalty=1.15,  # curb small-model repetition loops
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    gen = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--adapter")
    ap.add_argument("--input")
    ap.add_argument("--cwe")
    ap.add_argument("--description")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else {}
    model_id = args.model or cfg.get("model_id")
    if not model_id:
        ap.error("provide --model or --config with model_id")

    device = get_device()
    dtype = get_compute_dtype(device)
    print(f"[vulnfix] {describe_device()}")

    if args.demo:
        adapter = args.adapter or cfg.get("output_dir")
        print(f"[vulnfix] base={model_id}  adapter={adapter}")
        base_tok, base = load_model(model_id, None, device, dtype)
        ft_tok, ft = load_model(model_id, adapter, device, dtype)
        for c in DEMO_CASES:
            print("\n" + "=" * 80)
            print(f"CWE: {c.get('cwe')}")
            print("--- VULNERABLE ---")
            print(c["vulnerable"])
            print("\n--- BASE MODEL FIX ---")
            print(generate_fix(base_tok, base, device, c["vulnerable"], c.get("cwe"), c.get("description")))
            print("\n--- FINE-TUNED FIX ---")
            print(generate_fix(ft_tok, ft, device, c["vulnerable"], c.get("cwe"), c.get("description")))
        return

    code = open(args.input, encoding="utf-8").read() if args.input else sys.stdin.read()
    adapter = args.adapter or cfg.get("output_dir")
    tok, model = load_model(model_id, adapter, device, dtype)
    print(generate_fix(tok, model, device, code, args.cwe, args.description))


if __name__ == "__main__":
    main()
