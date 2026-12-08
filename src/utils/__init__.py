"""Shared utilities: config, seeding, logging, device, timing, checkpoints."""

from .config import Config, detect_environment, load_config, save_config
from .logger import get_logger
from .seed import seed_worker, set_seed
from .timer import Timer, timed

# Torch-dependent helpers are imported lazily so lightweight scripts work without torch.
try:
    from .checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint
    from .device import autocast_enabled, describe_device, get_device
except ImportError:  # pragma: no cover
    pass

__all__ = [
    "Config",
    "detect_environment",
    "load_config",
    "save_config",
    "get_logger",
    "seed_worker",
    "set_seed",
    "Timer",
    "timed",
    "latest_checkpoint",
    "load_checkpoint",
    "save_checkpoint",
    "autocast_enabled",
    "describe_device",
    "get_device",
]
