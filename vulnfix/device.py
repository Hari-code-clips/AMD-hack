"""Device-agnostic helpers so the SAME code runs on Apple Silicon (MPS), CPU,
and AMD Instinct (ROCm) with no changes.

KEY FACT that makes the local->AMD handoff work:
A ROCm build of PyTorch reuses the CUDA API. `torch.cuda.is_available()` returns
True on AMD GPUs, and tensors move to device "cuda". So selecting "cuda" here
automatically targets the AMD Instinct GPU on the ROCm box, while falling back to
MPS on your Mac and CPU anywhere else.
"""
from __future__ import annotations

import torch


def get_device() -> torch.device:
    """Pick the best available device: cuda (NVIDIA *or* AMD/ROCm) > mps > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def is_rocm() -> bool:
    """True if this PyTorch is a ROCm/AMD build (vs CUDA/NVIDIA)."""
    return getattr(torch.version, "hip", None) is not None


def get_compute_dtype(device: torch.device) -> torch.dtype:
    """bf16 on real accelerators (CUDA/ROCm); fp32 on MPS/CPU for stability.

    MPS bf16/fp16 training support is patchy, so we keep local smoke tests in
    fp32. On the AMD box the same call returns bf16 automatically.
    """
    if device.type == "cuda":
        return torch.bfloat16
    return torch.float32


def describe_device() -> str:
    """Human-readable one-liner for logs."""
    dev = get_device()
    if dev.type == "cuda":
        backend = "ROCm/AMD" if is_rocm() else "CUDA/NVIDIA"
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "unknown GPU"
        return f"cuda ({backend}) — {name}"
    return dev.type


if __name__ == "__main__":
    print(describe_device())
