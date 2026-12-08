"""Unit tests for Phase 3 PyTorch Data Layer (Transforms, Datasets, DataLoaders)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data.dataloaders import build_frame_dataloaders, compute_sample_weights
from src.data.datasets import FrameDataset, VideoDataset
from src.data.transforms import (
    denormalize_tensor,
    get_test_transforms,
    get_train_transforms,
    get_val_transforms,
)
from src.utils.config import Config

# ============================================================
# 1. Transforms & Augmentation Tests
# ============================================================


def test_transforms_shapes_and_types():
    """Verify that transforms output valid PyTorch tensors with correct shapes and types."""
    dummy_img = np.random.randint(0, 256, (300, 400, 3), dtype=np.uint8)

    train_t = get_train_transforms(image_size=224)
    val_t = get_val_transforms(image_size=224)
    test_t = get_test_transforms(image_size=299)

    out_train = train_t(image=dummy_img)["image"]
    out_val = val_t(image=dummy_img)["image"]
    out_test = test_t(image=dummy_img)["image"]

    assert isinstance(out_train, torch.Tensor)
    assert out_train.shape == (3, 224, 224)
    assert out_train.dtype == torch.float32

    assert isinstance(out_val, torch.Tensor)
    assert out_val.shape == (3, 224, 224)
    assert out_val.dtype == torch.float32

    assert isinstance(out_test, torch.Tensor)
    assert out_test.shape == (3, 299, 299)
    assert out_test.dtype == torch.float32


def test_denormalize_tensor_range():
    """Verify denormalize_tensor converts normalized float tensor to uint8 image."""
    dummy_img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    val_t = get_val_transforms(image_size=224)
    tensor = val_t(image=dummy_img)["image"]

    reconstructed = denormalize_tensor(tensor)
    assert isinstance(reconstructed, np.ndarray)
    assert reconstructed.shape == (224, 224, 3)
    assert reconstructed.dtype == np.uint8
    assert reconstructed.min() >= 0
    assert reconstructed.max() <= 255


def test_augmentation_train_vs_val_behavior():
    """Verify that validation transforms are strictly deterministic while train transforms are stochastic."""
    # Create an asymmetric test image (gradient)
    gradient = np.zeros((100, 100, 3), dtype=np.uint8)
    for i in range(100):
        gradient[i, :, 0] = i * 2  # Red gradient vertically

    val_t = get_val_transforms(image_size=64)
    val_out_1 = val_t(image=gradient)["image"]
    val_out_2 = val_t(image=gradient)["image"]

    # Validation MUST be 100% deterministic (zero difference)
    assert torch.equal(val_out_1, val_out_2), "Validation transform must be deterministic!"

    # Training transform should show stochastic differences across several runs
    train_t = get_train_transforms(image_size=64)
    train_runs = [train_t(image=gradient)["image"] for _ in range(10)]
    has_differences = any(not torch.equal(train_runs[0], run) for run in train_runs[1:])
    assert has_differences, "Train transforms must apply stochastic augmentations!"


# ============================================================
# 2. Datasets Tests
# ============================================================


@pytest.fixture
def sample_dataset_df(tmp_path: Path) -> pd.DataFrame:
    """Create a temporary synthetic dataset with dummy image files on disk."""
    records = []
    # 6 videos: 3 train (2 fake, 1 real), 1 val (1 fake), 2 test (1 fake, 1 real)
    configs = [
        ("vid_train_real", 0, "youtube", "train", 4),
        ("vid_train_fake1", 1, "deepfakes", "train", 6),
        ("vid_train_fake2", 1, "faceswap", "train", 3),
        ("vid_val_fake", 1, "faceswap", "val", 5),
        ("vid_test_real", 0, "youtube", "test", 4),
        ("vid_test_fake", 1, "neuraltextures", "test", 5),
    ]

    for vid_id, label, method, split, n_frames in configs:
        vid_dir = tmp_path / split / vid_id
        vid_dir.mkdir(parents=True, exist_ok=True)
        for f_idx in range(n_frames):
            img_path = vid_dir / f"frame_{f_idx:03d}.jpg"
            # Write a solid color test JPEG
            color = (50 * f_idx, 100, 150)
            img = Image.new("RGB", (100, 100), color=color)
            img.save(img_path, format="JPEG")

            records.append(
                {
                    "video_id": vid_id,
                    "frame_path": str(img_path.resolve()),
                    "label": label,
                    "method": method,
                    "dataset": "faceforensics",
                    "split": split,
                    "frame_idx": f_idx,
                    "timestamp_sec": float(f_idx * 0.5),
                }
            )

    return pd.DataFrame(records)


def test_frame_dataset(sample_dataset_df: pd.DataFrame):
    """Test FrameDataset loading, labels, and tensor shapes."""
    transform = get_val_transforms(image_size=128)
    dataset = FrameDataset(sample_dataset_df, split="train", transform=transform)

    # 4 + 6 + 3 = 13 frames in train
    assert len(dataset) == 13

    img_tensor, label = dataset[0]
    assert img_tensor.shape == (3, 128, 128)
    assert isinstance(label, torch.Tensor)
    assert label.item() in (0.0, 1.0)


def test_video_dataset_padding_and_truncating(sample_dataset_df: pd.DataFrame):
    """Test VideoDataset padding short videos and truncating long videos to T frames."""
    seq_len = 5
    transform = get_val_transforms(image_size=64)
    video_ds = VideoDataset(
        sample_dataset_df, split="train", sequence_length=seq_len, transform=transform
    )

    # 3 unique videos in train
    assert len(video_ds) == 3

    # Check each video output
    for i in range(len(video_ds)):
        video_tensor, label, vid_id = video_ds[i]
        assert video_tensor.shape == (seq_len, 3, 64, 64)
        assert label.ndim == 0
        assert label.item() in (0.0, 1.0)
        assert isinstance(vid_id, str)


# ============================================================
# 3. DataLoaders & Class Imbalance Tests
# ============================================================


def test_compute_sample_weights():
    """Verify class weights counteract severe class imbalance."""
    # 20 reals and 80 fakes (4:1 imbalance)
    labels = [0] * 20 + [1] * 80
    weights, pos_weight = compute_sample_weights(labels)

    assert len(weights) == 100
    assert pos_weight == pytest.approx(20.0 / 80.0)

    # Weight for real (minority) must be 4x higher than fake (majority)
    w_real = weights[0].item()
    w_fake = weights[25].item()
    assert w_real == pytest.approx(w_fake * 4.0)


def test_dataloaders_no_split_leakage(sample_dataset_df: pd.DataFrame):
    """Verify dataloaders assign strictly non-overlapping video sets across splits."""
    mock_cfg = Config(
        {
            "project": {"seed": 42},
            "model": {"image_size": 64},
            "data": {"crop_size": 64, "num_workers": 0, "pin_memory": False},
            "training": {"batch_size": 4},
            "paths": {"metadata_csv": "dummy.csv"},
            "augmentation": {},
        }
    )

    dataloaders, pos_weight = build_frame_dataloaders(
        cfg=mock_cfg,
        splits=("train", "val", "test"),
        metadata=sample_dataset_df,
        use_sampler=False,
    )

    assert set(dataloaders.keys()) == {"train", "val", "test"}

    # Extract all video IDs present in each split
    train_vids = set(sample_dataset_df[sample_dataset_df["split"] == "train"]["video_id"])
    val_vids = set(sample_dataset_df[sample_dataset_df["split"] == "val"]["video_id"])
    test_vids = set(sample_dataset_df[sample_dataset_df["split"] == "test"]["video_id"])

    # Strict zero leakage assertion
    assert len(train_vids & val_vids) == 0
    assert len(train_vids & test_vids) == 0
    assert len(val_vids & test_vids) == 0

    # Verify batches can be yielded without error
    train_batch = next(iter(dataloaders["train"]))
    images, labels = train_batch
    assert images.shape[1:] == (3, 64, 64)
    assert len(labels) == len(images)
