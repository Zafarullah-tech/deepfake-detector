"""Tests for deployment helpers: TorchScript export, startup weight download, upload cap, and usage logging."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from app.utils import get_max_upload_mb, log_usage_event
from scripts.export_model import export_torchscript
from src.inference.predictor import DeepfakePredictor
from src.models.cnn import build_cnn_model


def test_export_torchscript_roundtrip(tmp_path: Path) -> None:
    """Verify TorchScript traced model matches eager CNN logits."""
    model = build_cnn_model("efficientnet_b0", pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 64, 64)

    out_path = export_torchscript(model, tmp_path / "eff_ts.pt", image_size=64)
    assert out_path.exists()

    loaded = torch.jit.load(str(out_path))
    with torch.inference_mode():
        assert torch.allclose(model(x), loaded(x), atol=1e-4)


def test_startup_weight_download_and_threads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify predictor attempts startup download via DFD_CHECKPOINT_URL when configured."""
    ckpt_src = tmp_path / "remote_weights.pt"
    src_model = build_cnn_model("efficientnet_b0", pretrained=False)
    torch.save({"model_state": src_model.state_dict()}, ckpt_src)

    cfg_path = tmp_path / "cfg.yaml"
    ckpt_dir = tmp_path / "ckpts"
    cfg_path.write_text(
        f"paths:\n  checkpoints: '{ckpt_dir.as_posix()}'\n"
        "model:\n  name: efficientnet_b0\n  image_size: 64\n",
        encoding="utf-8",
    )

    # Mock urllib.request.urlretrieve to copy the local dummy checkpoint
    def fake_urlretrieve(url: str, filename: str) -> tuple[str, None]:
        Path(filename).write_bytes(ckpt_src.read_bytes())
        return filename, None

    monkeypatch.setenv("DFD_CHECKPOINT_URL", "https://example.com/efficientnet_b0_best.pt")
    monkeypatch.setenv("TORCH_NUM_THREADS", "2")
    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)

    mock_mtcnn = MagicMock()
    mock_mtcnn.detect.return_value = (np.array([[10.0, 10.0, 90.0, 90.0]]), np.array([0.99]))
    monkeypatch.setattr(DeepfakePredictor, "_mtcnn", mock_mtcnn)

    predictor = DeepfakePredictor(config_path=str(cfg_path), model_name="efficientnet_b0")
    assert (ckpt_dir / "efficientnet_b0_best.pt").exists()
    assert predictor.predict_image(np.full((100, 100, 3), 128, dtype=np.uint8))["verdict"] in {
        "real",
        "fake",
    }


def test_upload_limit_and_privacy_safe_logging(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify max upload env parsing and privacy-safe usage logging omit user filenames."""
    monkeypatch.setenv("DFD_MAX_UPLOAD_MB", "25")
    assert get_max_upload_mb() == 25

    monkeypatch.setenv("DFD_MAX_UPLOAD_MB", "invalid")
    assert get_max_upload_mb() == 50

    usage_logger = logging.getLogger("deepfake_detector.usage")
    usage_logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger="deepfake_detector.usage"):
            log_usage_event(
                media_type="image",
                model_name="efficientnet_b0",
                verdict="real",
                inference_time_ms=42,
                num_frames=1,
            )
    finally:
        usage_logger.propagate = False

    assert any('"media_type": "image"' in rec.message for rec in caplog.records)
    assert all("filename" not in rec.message for rec in caplog.records)
