"""Console + file logging."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def get_logger(
    name: str = "deepfake",
    log_dir: str | Path | None = None,
    level: int = logging.INFO,
    filename: str | None = None,
) -> logging.Logger:
    """Create (or fetch) a logger with a console handler and optional file handler.

    Safe to call repeatedly: handlers are never duplicated.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    # Prevent duplicate emission via the root logger
    logger.propagate = False

    # Attach console stdout handler once per logger instance
    if not any(getattr(h, "_dfd_console", False) for h in logger.handlers):
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter(_FORMAT, _DATE_FORMAT))
        console._dfd_console = True  # type: ignore[attr-defined]
        logger.addHandler(console)

    # Optionally attach a UTF-8 file handler if not already registered
    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_path = log_path / (filename or f"{name}.log")
        if not any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == file_path.resolve()
            for h in logger.handlers
        ):
            fh = logging.FileHandler(file_path, encoding="utf-8")
            fh.setFormatter(logging.Formatter(_FORMAT))
            logger.addHandler(fh)

    return logger
