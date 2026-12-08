"""Unit tests for Phase 4 CNN spatial models and Trainer class."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.cnn import (
    DeepfakeCNN,
    build_cnn_model,
    get_model_flops_and_params,
)
from src.training.trainer import BinaryFocalLossWithLogits, Trainer
from src.utils.config import Config

# ============================================================
# 1. CNN Model Architecture Tests
# ============================================================


def test_build_efficientnet_b0():
    """Verify EfficientNet-B0 architecture, feature extraction, and output shapes."""
    model = build_cnn_model("efficientnet_b0", pretrained=False, dropout=0.2)
    assert isinstance(model, DeepfakeCNN)
    assert model.num_features == 1280

    # Dummy batch of 2 images
    x = torch.randn(2, 3, 224, 224)

    # Test feature extraction
    feats = model.extract_features(x)
    assert feats.shape == (2, 1280)

    # Test forward pass (returns 1D logits tensor for binary classification)
    logits = model(x)
    assert logits.shape == (2,)


def test_build_xception():
    """Verify Xception architecture, feature extraction, and output shapes."""
    model = build_cnn_model("xception", pretrained=False, dropout=0.3)
    assert isinstance(model, DeepfakeCNN)
    assert model.num_features == 2048

    # Dummy batch of 2 images at 299x299 resolution
    x = torch.randn(2, 3, 299, 299)

    feats = model.extract_features(x)
    assert feats.shape == (2, 2048)

    logits = model(x)
    assert logits.shape == (2,)


def test_freeze_and_unfreeze_backbone():
    """Verify backbone freezing and unfreezing mechanisms."""
    model = build_cnn_model("efficientnet_b0", pretrained=False)

    # Initially all trainable
    assert all(p.requires_grad for p in model.parameters())

    # Freeze backbone
    model.freeze_backbone()
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())

    # Unfreeze backbone
    model.unfreeze_backbone()
    assert all(p.requires_grad for p in model.parameters())


def test_get_model_flops_and_params():
    """Verify parameter counts calculation."""
    model = build_cnn_model("efficientnet_b0", pretrained=False)
    total_params, trainable_params, flops = get_model_flops_and_params(
        model, input_size=(1, 3, 224, 224), device="cpu"
    )

    assert total_params > 4_000_000  # EfficientNet-B0 is ~5.3M params
    assert trainable_params == total_params


# ============================================================
# 2. Loss Functions and Trainer Smoke Tests
# ============================================================


def test_binary_focal_loss():
    """Verify BinaryFocalLossWithLogits calculation and backpropagation."""
    loss_fn = BinaryFocalLossWithLogits(alpha=0.25, gamma=2.0)
    logits = torch.randn(4, requires_grad=True)
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0])

    loss = loss_fn(logits, targets)
    assert loss.ndim == 0
    assert loss.item() > 0.0

    loss.backward()
    assert logits.grad is not None


def test_trainer_smoke_run(tmp_path: Path):
    """Smoke test running 2 epochs of Trainer on synthetic DataLoaders."""
    device = torch.device("cpu")
    model = build_cnn_model("efficientnet_b0", pretrained=False)

    # Create synthetic dataset: 16 samples train, 8 samples val
    x_train = torch.randn(16, 3, 224, 224)
    y_train = torch.tensor([0.0, 1.0] * 8)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=4, shuffle=True)

    x_val = torch.randn(8, 3, 224, 224)
    y_val = torch.tensor([0.0, 1.0] * 4)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=4, shuffle=False)

    mock_cfg = Config(
        {
            "project": {"seed": 42},
            "paths": {
                "checkpoints": str(tmp_path / "checkpoints"),
                "logs": str(tmp_path / "logs"),
            },
            "training": {
                "epochs": 2,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
                "loss": "bce",
                "optimizer": "adamw",
                "scheduler": "cosine",
                "mixed_precision": False,  # CPU
                "gradient_clip_norm": 1.0,
                "early_stopping": {"patience": 3, "metric": "val_auc", "mode": "max"},
                "two_stage": {"enabled": True, "stage1_epochs": 1, "stage2_lr": 1e-4},
            },
        }
    )

    trainer = Trainer(
        model=model,
        cfg=mock_cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        pos_weight=1.0,
        device=device,
        checkpoint_dir=tmp_path / "checkpoints",
        log_dir=tmp_path / "logs",
        experiment_name="test_run",
    )

    results = trainer.fit()
    assert results["best_epoch"] >= 1
    assert (tmp_path / "checkpoints" / "test_run_last.pt").exists()
    assert (tmp_path / "logs" / "test_run" / "metrics.csv").exists()
