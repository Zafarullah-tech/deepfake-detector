"""Reproducibility helpers."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (if installed).

    Args:
        seed: Global random seed.
        deterministic: If True, force deterministic cuDNN kernels (slower, reproducible).
    """
    # Seed standard library and NumPy RNGs first
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        # Seed CPU and all CUDA RNGs
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            # Enforce deterministic convolution kernels at a small speed cost
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = True
    except ImportError:  # allows light-weight scripts without torch
        pass


def seed_worker(worker_id: int) -> None:
    """Use as DataLoader worker_init_fn so augmentations are reproducible."""
    try:
        import torch

        worker_seed = torch.initial_seed() % 2**32
    except ImportError:
        worker_seed = worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
