# app/utils.py
"""Utility helpers for the Streamlit deepfake detector app.

- ``load_predictor`` caches the ``DeepfakePredictor`` instance.
- ``cache_report`` stores the latest inference report in ``st.session_state``.
- ``save_json_report`` writes a JSON file for download.
- ``download_button`` creates a download link for arbitrary binary data.
"""

from __future__ import annotations

import base64
import json
import os
from datetime import datetime, timezone
from typing import Any

import streamlit as st

# Import the predictor and logger from the project codebase
from src.inference.predictor import DeepfakePredictor
from src.utils.logger import get_logger

_USAGE_LOGGER = get_logger("deepfake_detector.usage", log_dir="outputs/logs", filename="usage.log")


def get_max_upload_mb() -> int:
    """Return configured maximum upload size in MB (defaults to 50 MB)."""
    raw = os.environ.get("DFD_MAX_UPLOAD_MB", "50")
    try:
        return max(1, int(raw))
    except ValueError:
        return 50


def log_usage_event(
    media_type: str,
    model_name: str,
    verdict: str,
    inference_time_ms: int,
    num_frames: int = 1,
    status: str = "ok",
) -> None:
    """Log anonymized usage metrics without storing filenames, user IDs, or media."""
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "media_type": media_type,
        "model": model_name,
        "verdict": verdict,
        "latency_ms": inference_time_ms,
        "frames": num_frames,
        "status": status,
    }
    _USAGE_LOGGER.info(json.dumps(payload))


@st.cache_resource(show_spinner=False)
def load_predictor(
    config_path: str = "configs/default.yaml",
    model_name: str = "efficientnet_b0",
    threshold: float = 0.5,
) -> DeepfakePredictor:
    """Load and cache the ``DeepfakePredictor``.

    The function is wrapped with ``st.cache_resource`` so each model
    architecture is instantiated and cached once.
    """
    return DeepfakePredictor(
        config_path=config_path,
        model_name=model_name,
        threshold=threshold,
    )


def cache_report(report: dict[str, Any]) -> None:
    """Store the most recent inference report in ``st.session_state``.

    ``report`` must be JSON-serialisable.  The function also timestamps the
    report for later export.
    """
    st.session_state.last_report = report


def save_json_report(report: dict[str, Any]) -> str:
    """Serialize ``report`` to a JSON string and return a base64 data URL.

    The returned URL can be used with ``st.markdown`` to create a download link.
    """
    clean_report = {}
    for k, v in report.items():
        if k in ("face_crops", "heatmaps"):
            continue
        if hasattr(v, "tolist"):
            clean_report[k] = v.tolist()
        elif isinstance(v, (list, tuple)):
            clean_report[k] = [x.tolist() if hasattr(x, "tolist") else x for x in v]
        else:
            clean_report[k] = v
    json_str = json.dumps(clean_report, indent=2, default=str)
    b64 = base64.b64encode(json_str.encode()).decode()
    href = f"data:application/json;base64,{b64}"
    return href


def download_button(label: str, data_url: str, filename: str) -> None:
    """Render a download button using a hidden <a> tag.

    Parameters
    ----------
    label: str
        Button label displayed to the user.
    data_url: str
        ``data:...`` URL (e.g., from ``save_json_report``).
    filename: str
        Suggested filename when saved.
    """
    st.markdown(
        f"""
        <a download='{filename}' href='{data_url}' style='text-decoration:none'>
            <button class='download-btn'>{label}</button>
        </a>
        """,
        unsafe_allow_html=True,
    )
