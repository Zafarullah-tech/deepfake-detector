"""Timing utilities (CUDA-aware)."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from typing import Any


def _sync() -> None:
    """Synchronize CUDA streams so timing includes pending GPU kernels."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


class Timer:
    """Context manager measuring wall-clock time in milliseconds.

    Example:
        with Timer(sync_cuda=True) as t:
            model(x)
        print(t.elapsed_ms)
    """

    def __init__(self, sync_cuda: bool = False) -> None:
        """Initialize timer with optional CUDA stream synchronization."""
        self.sync_cuda = sync_cuda
        self.elapsed_ms: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> Timer:
        """Start high-resolution wall-clock measurement."""
        if self.sync_cuda:
            _sync()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        """Stop timer and record elapsed milliseconds."""
        if self.sync_cuda:
            _sync()
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


def timed(logger: Any | None = None, sync_cuda: bool = False) -> Callable:
    """Decorator that logs how long a function took."""

    def decorator(fn: Callable) -> Callable:
        """Wrap target callable with Timer measurement."""

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """Execute wrapped function and emit elapsed duration."""
            with Timer(sync_cuda=sync_cuda) as t:
                result = fn(*args, **kwargs)
            msg = f"{fn.__qualname__} took {t.elapsed_ms:.1f} ms"
            (logger.info if logger else print)(msg)
            return result

        return wrapper

    return decorator
