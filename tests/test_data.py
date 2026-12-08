"""Unit tests for Phase 2 data preparation pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.face_extractor import ExtractedFace, FaceExtractor
from src.data.frame_sampler import FrameSampler
from src.data.split import create_video_level_splits, verify_no_leakage

# ============================================================
# 1. Frame Sampler Tests
# ============================================================


def test_frame_sampler_indices_computation():
    """Verify that target frame indices are evenly distributed."""
    sampler = FrameSampler(num_frames=5)

    # Case A: Video has more frames than K (e.g. 100 frames)
    indices = sampler._compute_target_indices(100)
    assert len(indices) == 5
    assert indices[0] == 0
    assert indices[-1] == 99
    # Differences should be roughly equal (approx 25 frames apart)
    diffs = [indices[i + 1] - indices[i] for i in range(len(indices) - 1)]
    assert all(23 <= d <= 26 for d in diffs)

    # Case B: Video has fewer frames than K (e.g. 3 frames)
    indices_short = sampler._compute_target_indices(3)
    assert indices_short == [0, 1, 2]

    # Case C: Video has exactly K frames
    indices_exact = sampler._compute_target_indices(5)
    assert indices_exact == [0, 1, 2, 3, 4]


def test_frame_sampler_file_not_found():
    """Verify informative error on missing video path."""
    sampler = FrameSampler(num_frames=10)
    with pytest.raises(FileNotFoundError):
        sampler.sample("non_existent_video_path_xyz123.mp4")


def test_frame_sampler_invalid_arguments():
    """Verify value error on non-positive num_frames."""
    with pytest.raises(ValueError):
        FrameSampler(num_frames=0)
    with pytest.raises(ValueError):
        FrameSampler(num_frames=-5)


# ============================================================
# 2. Face Extractor Tests
# ============================================================


def test_face_extractor_margin_and_clamping():
    """Verify that bounding box margin expands box and clamps within image bounds."""
    frame_w, frame_h = 1000, 800
    bbox = (200, 200, 400, 400)  # w=200, h=200
    margin = 0.25  # 25% on each side -> dx=50, dy=50

    x1_m, y1_m, x2_m, y2_m = FaceExtractor.apply_margin(bbox, frame_w, frame_h, margin)
    assert x1_m == 150
    assert y1_m == 150
    assert x2_m == 450
    assert y2_m == 450

    # Test clamping near image edges
    edge_bbox = (10, 10, 200, 200)
    x1_e, y1_e, x2_e, y2_e = FaceExtractor.apply_margin(edge_bbox, frame_w, frame_h, margin)
    assert x1_e == 0  # Clamped to 0
    assert y1_e == 0  # Clamped to 0

    far_bbox = (900, 700, 990, 790)
    x1_f, y1_f, x2_f, y2_f = FaceExtractor.apply_margin(far_bbox, frame_w, frame_h, margin)
    assert x2_f == frame_w  # Clamped to frame width
    assert y2_f == frame_h  # Clamped to frame height


def test_face_extractor_fullframe_backend():
    """Verify fullframe mode returns resized image with correct metadata."""
    extractor = FaceExtractor(backend="fullframe", crop_size=224)
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    dummy_img[100:300, 100:300] = 255  # white square

    face = extractor.extract_face(dummy_img, frame_id="test_frame")
    assert face is not None
    assert isinstance(face, ExtractedFace)
    assert face.crop_rgb.shape == (224, 224, 3)
    assert face.detector == "fullframe"
    assert face.bbox == (0, 0, 640, 480)
    assert face.confidence == 1.0


def test_face_extractor_save_crop(tmp_path: Path):
    """Verify saving crop to disk produces a valid readable JPEG."""
    extractor = FaceExtractor(backend="fullframe", crop_size=299, jpeg_quality=90)
    crop = np.random.randint(0, 256, (299, 299, 3), dtype=np.uint8)
    save_path = tmp_path / "subdir" / "test_crop.jpg"

    extractor.save_crop(crop, save_path)
    assert save_path.exists()

    loaded = Image.open(save_path)
    assert loaded.size == (299, 299)
    assert loaded.format == "JPEG"


# ============================================================
# 3. Video-Level Splitting & Zero Data Leakage Tests
# ============================================================


def test_video_level_splits_zero_leakage():
    """Verify that splitting occurs strictly at video level with zero leakage."""
    # Create synthetic dataset with 60 videos, 5 frames each = 300 rows
    records = []
    methods = ["youtube", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]

    for vid_idx in range(60):
        vid_id = f"video_{vid_idx:03d}"
        method = methods[vid_idx % len(methods)]
        label = 0 if method == "youtube" else 1
        for frame_idx in range(5):
            records.append(
                {
                    "video_id": vid_id,
                    "frame_path": f"/fake/path/{vid_id}/crop_{frame_idx}.jpg",
                    "label": label,
                    "method": method,
                    "dataset": "faceforensics",
                }
            )

    df = pd.DataFrame(records)
    assert len(df) == 300
    assert df["video_id"].nunique() == 60

    # Apply video-level split (70/15/15)
    split_df = create_video_level_splits(
        df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )

    # Check splits assigned
    assert "split" in split_df.columns
    assert set(split_df["split"].unique()) == {"train", "val", "test"}

    # ZERO LEAKAGE ASSERTIONS
    train_vids = set(split_df[split_df["split"] == "train"]["video_id"])
    val_vids = set(split_df[split_df["split"] == "val"]["video_id"])
    test_vids = set(split_df[split_df["split"] == "test"]["video_id"])

    assert len(train_vids & val_vids) == 0, "Train and Val share videos!"
    assert len(train_vids & test_vids) == 0, "Train and Test share videos!"
    assert len(val_vids & test_vids) == 0, "Val and Test share videos!"
    assert len(train_vids | val_vids | test_vids) == 60

    # Verify every frame of a video has the same split
    for vid, grp in split_df.groupby("video_id"):
        assert grp["split"].nunique() == 1, f"Video {vid} has multiple splits!"


def test_video_level_splits_leakage_assertion_raises():
    """Verify that verify_no_leakage catches simulated data leakage."""
    leaky_df = pd.DataFrame(
        [
            {"video_id": "vid_01", "split": "train"},
            {"video_id": "vid_01", "split": "test"},  # LEAK!
            {"video_id": "vid_02", "split": "val"},
        ]
    )

    with pytest.raises(AssertionError, match="DATA LEAKAGE DETECTED"):
        verify_no_leakage(leaky_df)


def test_celebdf_test_only_role():
    """Verify that dataset configured with 'test_only' puts all videos in test."""
    records = [
        {"video_id": f"ff_{i}", "label": 0, "method": "youtube", "dataset": "faceforensics"}
        for i in range(20)
    ] + [
        {"video_id": f"celeb_{i}", "label": 1, "method": "synthesis", "dataset": "celebdf"}
        for i in range(10)
    ]
    df = pd.DataFrame(records)

    split_df = create_video_level_splits(
        df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        dataset_roles={"faceforensics": "split", "celebdf": "test_only"},
    )

    celeb_splits = split_df[split_df["dataset"] == "celebdf"]["split"].unique()
    assert list(celeb_splits) == ["test"]
