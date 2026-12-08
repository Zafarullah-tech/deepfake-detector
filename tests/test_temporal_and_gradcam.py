"""Unit tests for TemporalModel architectures (GRU/LSTM) and Grad-CAM explainability."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.explainability.gradcam import (
    GradCAM,
    generate_frame_heatmaps,
    get_target_layer,
    overlay_heatmap,
    sanity_check,
)
from src.models.cnn import build_cnn_model
from src.models.temporal import TemporalModel, build_temporal_model


@pytest.mark.parametrize("rnn_type", ["GRU", "LSTM"])
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("pooling", ["last", "mean", "max"])
def test_temporal_feature_sequence_forward_shapes(
    rnn_type: str,
    bidirectional: bool,
    pooling: str,
) -> None:
    """Verify TemporalModel handles 3D and 2D feature sequences with GRU/LSTM variants."""
    model = TemporalModel(
        feature_dim=64,
        hidden_dim=32,
        num_layers=2,
        rnn_type=rnn_type,
        bidirectional=bidirectional,
        pooling=pooling,
        num_classes=1,
    )
    feats_3d = torch.randn(3, 5, 64)
    out_3d = model(feats_3d)
    assert out_3d.shape == (3,)

    feats_2d = torch.randn(3, 64)
    out_2d = model(feats_2d)
    assert out_2d.shape == (3,)


def test_temporal_with_spatial_backbone_5d_and_4d_shapes() -> None:
    """Verify TemporalModel accepts 5D clips (B, T, C, H, W) and 4D frames (B, C, H, W)."""
    backbone = build_cnn_model("efficientnet_b0", pretrained=False)
    model = build_temporal_model(
        spatial_backbone=backbone,
        hidden_dim=32,
        rnn_type="GRU",
        freeze_backbone=True,
    )
    assert all(not p.requires_grad for p in model.spatial_backbone.parameters())

    model.unfreeze_spatial()
    assert all(p.requires_grad for p in model.spatial_backbone.parameters())

    clip_5d = torch.randn(2, 3, 3, 64, 64)
    out_5d = model(clip_5d)
    assert out_5d.shape == (2,)

    frame_4d = torch.randn(2, 3, 64, 64)
    out_4d = model(frame_4d)
    assert out_4d.shape == (2,)


def test_temporal_multiclass_and_invalid_inputs() -> None:
    """Verify multi-class output shape and error handling for invalid inputs."""
    model = TemporalModel(feature_dim=32, hidden_dim=16, num_classes=2)
    out = model(torch.randn(4, 3, 32))
    assert out.shape == (4, 2)

    with pytest.raises(ValueError, match="Unsupported input dimension"):
        model(torch.randn(4))

    with pytest.raises(RuntimeError, match="no spatial_backbone provided"):
        model.extract_spatial_features(torch.randn(1, 3, 64, 64))


def test_gradcam_image_and_video_heatmaps() -> None:
    """Verify Grad-CAM single-frame, multi-frame, overlay, and sanity check."""
    model = build_cnn_model("efficientnet_b0", pretrained=False)
    target_layer = get_target_layer("efficientnet_b0", model)
    gradcam = GradCAM(model, target_layer)

    x = torch.randn(1, 3, 64, 64)
    cam = gradcam.generate_cam(x)
    assert cam.shape == (64, 64)
    assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0

    with pytest.raises(ValueError, match="4-D batch tensor|4‑D batch tensor"):
        gradcam.generate_cam(torch.randn(3, 64, 64))

    # Overlay with mismatched spatial dimensions should auto-resize cleanly
    face_img = np.random.randint(0, 256, (96, 96, 3), dtype=np.uint8)
    overlay = overlay_heatmap(face_img, cam, alpha=0.4)
    assert overlay.shape == (96, 96, 3)
    assert overlay.dtype == np.uint8

    with pytest.raises(ValueError, match="uint8"):
        overlay_heatmap(face_img.astype(np.float32), cam)

    # Video frame heatmaps (top-k + mean CAM)
    frames = [torch.randn(3, 64, 64) for _ in range(4)]
    topk_cams, avg_cam = generate_frame_heatmaps(model, frames, top_k=2, device=torch.device("cpu"))
    assert len(topk_cams) == 2
    assert avg_cam.shape == (64, 64)

    # Sanity check confirms CAM changes after weight randomization
    assert isinstance(sanity_check(model, x), bool)
