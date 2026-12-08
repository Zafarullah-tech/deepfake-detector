"""Device selection with CPU fallback."""

from __future__ import annotations

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Pick a torch device.

    Args:
        preference: 'auto' (cuda > mps > cpu), 'cuda', 'mps' or 'cpu'.
            If the requested accelerator is unavailable, falls back to CPU.
    """
    preference = preference.lower()
    # Prefer NVIDIA CUDA when available and allowed
    if preference in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    # Next fall back to Apple Silicon MPS if present
    if (
        preference in ("auto", "mps")
        and getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")
    # Default safe CPU fallback
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    """Human-readable device description for logs and the UI."""
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        return f"CUDA: {props.name} ({props.total_memory / 1024**3:.1f} GB)"
    if device.type == "mps":
        return "Apple MPS"
    return "CPU"


def autocast_enabled(device: torch.device, requested: bool = True) -> bool:
    """Mixed precision is only enabled on CUDA."""
    return bool(requested and device.type == "cuda")
