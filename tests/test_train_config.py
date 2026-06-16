"""Tests for LoRA config wiring — so r/rsLoRA are threaded from YAML and nobody
trips the alpha/r scale-halving footgun (raising r at fixed alpha silently
shrinks the effective update; rsLoRA fixes it)."""
from vulnfix.train import build_lora_config


def test_defaults_match_prior_behavior():
    cfg = build_lora_config({})
    assert cfg.r == 16
    assert cfg.lora_alpha == 32
    assert cfg.use_rslora is False          # opt-in; default off keeps old runs identical


def test_rslora_and_rank_thread_through():
    cfg = build_lora_config({"r": 32, "alpha": 64, "dropout": 0.1, "use_rslora": True})
    assert cfg.r == 32
    assert cfg.lora_alpha == 64
    assert cfg.lora_dropout == 0.1
    assert cfg.use_rslora is True


def test_targets_attention_and_mlp_projections():
    cfg = build_lora_config({})
    assert "q_proj" in cfg.target_modules
    assert "down_proj" in cfg.target_modules
