"""Efficiency benchmarking module for Deepfake Detection models.

Measures:
- Parameter count (Total & Trainable)
- Checkpoint file size on disk (MB)
- Inference latency per frame (ms) with warm-up and statistical averaging
- Throughput (frames per second)
- Peak GPU/CPU memory consumption (MB)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

from src.models.cnn import get_model_flops_and_params
from src.utils.device import describe_device, get_device

logger = logging.getLogger("deepfake_detector.evaluation.benchmark")


def measure_inference_latency_and_throughput(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
    device: torch.device | None = None,
    num_warmup: int = 15,
    num_runs: int = 60,
) -> dict[str, float]:
    """Measure inference latency per frame and frames-per-second throughput.

    Includes warm-up runs to ensure CUDA kernels / caches are hot and avoid
    cold-start timing distortions.

    Args:
        model: PyTorch model.
        input_size: Shape of dummy batch (B, C, H, W).
        device: Device to benchmark on (defaults to auto).
        num_warmup: Number of warm-up iterations.
        num_runs: Number of timed benchmark iterations.

    Returns:
        Dict with keys: 'latency_ms_mean', 'latency_ms_std', 'latency_ms_p95', 'throughput_fps'.
    """
    dev = device or get_device("auto")
    model = model.to(dev).eval()
    dummy_input = torch.randn(*input_size, device=dev)
    batch_size = input_size[0]

    # 1. Warm-up iterations
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    # 2. Timed benchmarking runs
    durations_ms: list[float] = []

    with torch.no_grad():
        if dev.type == "cuda":
            for _ in range(num_runs):
                starter = torch.cuda.Event(enable_timing=True)
                ender = torch.cuda.Event(enable_timing=True)

                starter.record()
                _ = model(dummy_input)
                ender.record()

                torch.cuda.synchronize(dev)
                durations_ms.append(starter.elapsed_time(ender) / batch_size)
        else:
            for _ in range(num_runs):
                t0 = time.perf_counter()
                _ = model(dummy_input)
                t1 = time.perf_counter()
                durations_ms.append(((t1 - t0) * 1000.0) / batch_size)

    durations_arr = np.array(durations_ms, dtype=float)
    mean_ms = float(np.mean(durations_arr))
    std_ms = float(np.std(durations_arr))
    p95_ms = float(np.percentile(durations_arr, 95))
    fps = float(1000.0 / mean_ms) if mean_ms > 0 else 0.0

    return {
        "latency_ms_mean": round(mean_ms, 2),
        "latency_ms_std": round(std_ms, 2),
        "latency_ms_p95": round(p95_ms, 2),
        "throughput_fps": round(fps, 1),
    }


def measure_peak_memory_mb(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (16, 3, 224, 224),
    device: torch.device | None = None,
) -> float:
    """Measure peak memory consumption during forward pass in MB."""
    dev = device or get_device("auto")
    model = model.to(dev).eval()

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        dummy_input = torch.randn(*input_size, device=dev)
        with torch.no_grad():
            _ = model(dummy_input)
        torch.cuda.synchronize(dev)
        peak_bytes = torch.cuda.max_memory_allocated(dev)
        return round(float(peak_bytes / (1024**2)), 2)

    # CPU fallback: process memory RSS
    if psutil is not None:
        dummy_input = torch.randn(*input_size, device=dev)
        with torch.no_grad():
            _ = model(dummy_input)
        rss_bytes = psutil.Process().memory_info().rss
        return round(float(rss_bytes / (1024**2)), 2)

    return 0.0


def measure_checkpoint_size_mb(checkpoint_path: str | Path) -> float:
    """Return checkpoint file size in Megabytes (MB)."""
    p = Path(checkpoint_path)
    if not p.is_file():
        return 0.0
    return round(float(p.stat().st_size / (1024**2)), 2)


def benchmark_model_profile(
    model: nn.Module,
    model_name: str,
    image_size: int = 224,
    checkpoint_path: str | Path | None = None,
    device: torch.device | None = None,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Run full benchmarking suite on a model architecture.

    Returns:
        Structured dictionary with model parameters, FLOPs, latency, throughput,
        peak memory, and checkpoint file size.
    """
    dev = device or get_device("auto")
    try:
        total_params, trainable_params, flops = get_model_flops_and_params(
            model, input_size=(1, 3, image_size, image_size), device=dev
        )
    except Exception as e:
        logger.warning(f"Failed to compute FLOPs/params: {e}. Setting values to zero.")
        total_params, trainable_params, flops = 0, 0, None

    # Ensure any thop profiling hooks are removed before regular inference timing
    def _clear_thop_hooks(m: nn.Module) -> None:
        """Recursively clear forward/pre/back hooks that thop may have attached.
        thop registers hooks on each submodule; they expect a `total_ops` attribute
        which is absent in standard Conv2d layers, causing AttributeError during
        normal inference. This helper removes those hooks from the entire model
        hierarchy.
        """
        if hasattr(m, "_forward_hooks"):
            m._forward_hooks.clear()
        if hasattr(m, "_forward_pre_hooks"):
            m._forward_pre_hooks.clear()
        if hasattr(m, "_backward_hooks"):
            m._backward_hooks.clear()
        for child in m.children():
            _clear_thop_hooks(child)

    _clear_thop_hooks(model)
    if hasattr(model, "_forward_hooks"):
        model._forward_hooks.clear()
    if hasattr(model, "_forward_pre_hooks"):
        model._forward_pre_hooks.clear()
    if hasattr(model, "_backward_hooks"):
        model._backward_hooks.clear()

    timing = measure_inference_latency_and_throughput(
        model, input_size=(batch_size, 3, image_size, image_size), device=dev
    )

    mem_mb = measure_peak_memory_mb(
        model, input_size=(max(8, batch_size), 3, image_size, image_size), device=dev
    )

    ckpt_mb = measure_checkpoint_size_mb(checkpoint_path) if checkpoint_path else 0.0

    return {
        "model_name": model_name,
        "image_size": f"{image_size}x{image_size}",
        "total_params_m": round(total_params / 1e6, 2),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "flops_g": round((flops / 1e9), 2) if flops else None,
        "checkpoint_size_mb": ckpt_mb,
        "latency_ms_per_frame": timing["latency_ms_mean"],
        "throughput_fps": timing["throughput_fps"],
        "peak_memory_mb": mem_mb,
        "device": describe_device(dev),
    }
