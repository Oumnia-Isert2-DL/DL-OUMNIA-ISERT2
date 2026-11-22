"""Shared algorithm policy and seeds for benchmark and training processes."""

import os
import random

import numpy as np
import torch

MODES = ("strict", "warn", "off")


def determinism_mode(config):
    """Legacy configs remain valid: CUDA defaults to warn, CPU to strict."""
    mode = config.get("determinism", "warn" if config["device"] == "cuda" else "strict")
    if mode not in MODES:
        raise ValueError("determinism must be strict, warn or off")
    return mode


def configure_reproducibility(config):
    """Apply before model construction; checkpoint restore must run afterwards.

    Warn mode uses deterministic kernels where available but allows unsupported
    operations with visible PyTorch warnings. It cannot promise bitwise results.
    Off removes algorithm restrictions, while retaining seeds and sampler order.
    """
    mode = determinism_mode(config)
    if config["device"] == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(mode != "off", warn_only=mode == "warn")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = mode != "off"
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])  # Seeds CPU and all CUDA devices.
    return mode
