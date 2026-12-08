"""YAML configuration loading with environment detection and CLI overrides."""

from __future__ import annotations

import copy
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def detect_environment() -> str:
    """Return 'kaggle', 'colab', or 'local'."""
    if os.path.exists("/kaggle/working") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    if "COLAB_GPU" in os.environ or os.path.exists("/content/sample_data"):
        return "colab"
    return "local"


class Config(dict):
    """Dict with attribute access and dotted-key lookup.

    Example:
        cfg = load_config("configs/default.yaml")
        cfg.training.epochs
        cfg.get_path("training.batch_size", default=16)
    """

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        """Recursively wrap nested mappings as Config objects."""
        super().__init__()
        for key, value in (data or {}).items():
            self[key] = self._wrap(value)

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        """Convert plain dicts (including those inside lists) into Config instances."""
        if isinstance(value, dict) and not isinstance(value, Config):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(v) for v in value]
        return value

    def __getattr__(self, name: str) -> Any:
        """Enable attribute-style lookup (e.g. ``cfg.training.epochs``)."""
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"Config has no key '{name}'") from exc

    def __setattr__(self, name: str, value: Any) -> None:
        """Wrap assigned values so nested updates remain Config instances."""
        self[name] = self._wrap(value)

    def get_path(self, dotted: str, default: Any = None) -> Any:
        """Look up 'a.b.c' safely."""
        node: Any = self
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node

    def to_dict(self) -> dict[str, Any]:
        """Convert Config tree back into plain Python dicts for YAML serialization."""
        out: dict[str, Any] = {}
        for key, value in self.items():
            if isinstance(value, Config):
                out[key] = value.to_dict()
            elif isinstance(value, list):
                out[key] = [v.to_dict() if isinstance(v, Config) else v for v in value]
            else:
                out[key] = value
        return out


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* keys into a deep copy of *base*."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    """Set a nested dictionary key specified in dot notation (e.g. ``training.epochs``)."""
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set '{dotted}': '{part}' is not a section")
    node[parts[-1]] = value


def parse_overrides(pairs: Iterable[str]) -> dict[str, Any]:
    """Parse ['training.epochs=5', 'model.name=xception'] into a nested dict."""
    result: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Override must look like key=value, got: {pair!r}")
        key, raw = pair.split("=", 1)
        _set_dotted(result, key.strip(), yaml.safe_load(raw))  # parses ints, bools, lists
    return result


def _resolve_paths(paths: dict[str, Any]) -> dict[str, Any]:
    """Resolve relative config paths against the repository root."""
    resolved = {}
    for key, value in paths.items():
        p = Path(str(value)).expanduser()
        resolved[key] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    return resolved


def load_config(
    path: str | Path = "configs/default.yaml",
    overrides: Iterable[str] | None = None,
    apply_environment: bool = True,
) -> Config:
    """Load YAML, apply environment profile, apply overrides, resolve paths.

    Priority (low -> high): YAML < environment profile < DFD_DATA_ROOT env var < overrides.
    """
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path, encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}

    env = detect_environment()
    profiles = data.get("environments", {}) or {}
    if apply_environment and env in profiles:
        data = _deep_merge(data, profiles[env])

    data_root = os.environ.get("DFD_DATA_ROOT")
    if data_root:
        for key in ("data_raw", "data_interim", "data_processed"):
            data["paths"][key] = str(Path(data_root) / Path(key).name.replace("data_", ""))
        data["paths"]["metadata_csv"] = str(Path(data_root) / "processed" / "metadata.csv")

    if overrides:
        data = _deep_merge(data, parse_overrides(overrides))

    data["paths"] = _resolve_paths(data.get("paths", {}))
    data["runtime"] = {"environment": env, "project_root": str(PROJECT_ROOT)}
    return Config(data)


def save_config(cfg: Config, path: str | Path) -> None:
    """Persist the resolved config next to a run's outputs for reproducibility."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
