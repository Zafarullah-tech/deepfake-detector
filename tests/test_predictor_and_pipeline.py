"""Tests for DeepfakePredictor edge cases and end-to-end 3-sample-file smoke pipeline."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.dataloaders import build_frame_dataloaders
from src.data.face_extractor import FaceExtractor
from src.data.frame_sampler import FrameSampler
from src.data.split import create_video_level_splits, verify_no_leakage
from src.evaluation.metrics import compute_binary_metrics
from src.inference.predictor import DeepfakePredictor
from src.models.cnn import build_cnn_model
from src.training.trainer import Trainer
from src.utils.checkpoint import load_checkpoint
from src.utils.config import Config
from src.utils.seed import set_seed


@pytest.fixture
def isolated_predictor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DeepfakePredictor:
    """Create a DeepfakePredictor with mocked MTCNN and no external checkpoint dependency."""
    cfg_path = tmp_path / "test_cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "project:",
                "  name: test-detector",
                "  seed: 42",
                "paths:",
                f"  checkpoints: '{(tmp_path / 'ckpts').as_posix()}'",
                "model:",
                "  name: efficientnet_b0",
                "  image_size: 64",
                "inference:",
                "  threshold: 0.5",
                "  temperature: 1.0",
                "  max_file_size_mb: 10",
            ]
        ),
        encoding="utf-8",
    )
    mock_mtcnn = MagicMock()
    mock_mtcnn.detect.return_value = (np.array([[10.0, 10.0, 90.0, 90.0]]), np.array([0.99]))
    monkeypatch.setattr(DeepfakePredictor, "_mtcnn", mock_mtcnn)
    return DeepfakePredictor(config_path=str(cfg_path), model_name="efficientnet_b0")


def _write_sample_image(path: Path, color: tuple[int, int, int] = (180, 150, 130)) -> Path:
    img = np.full((120, 120, 3), color, dtype=np.uint8)
    cv2.circle(img, (60, 60), 35, (210, 180, 160), -1)
    cv2.imwrite(str(path), img)
    return path


def _write_sample_video(path: Path, n_frames: int = 8) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (120, 120))
    for i in range(n_frames):
        frame = np.full((120, 120, 3), 120 + i * 5, dtype=np.uint8)
        cv2.circle(frame, (60, 60), 30, (200, 170, 150), -1)
        writer.write(frame)
    writer.release()
    return path


def test_predictor_invalid_inputs_and_edge_cases(
    isolated_predictor: DeepfakePredictor,
    tmp_path: Path,
) -> None:
    """Verify predictor handles missing files, empty/grayscale/RGBA images, and invalid params."""
    with pytest.raises(FileNotFoundError):
        isolated_predictor.predict_image(tmp_path / "does_not_exist.jpg")

    with pytest.raises(TypeError):
        isolated_predictor.predict_image(12345)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="empty"):
        isolated_predictor.predict_image(np.zeros((0, 0, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="temperature"):
        isolated_predictor._apply_temperature(torch.tensor([0.5]), temperature=0.0)

    # Grayscale (2D) and RGBA (4-channel) arrays should run cleanly
    gray_res = isolated_predictor.predict_image(np.full((100, 100), 128, dtype=np.uint8))
    assert gray_res["verdict"] in {"real", "fake"}

    rgba_res = isolated_predictor.predict_image(np.full((100, 100, 4), 128, dtype=np.uint8))
    assert rgba_res["verdict"] in {"real", "fake"}


def test_predictor_no_face_detected_and_fullframe_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify behavior when MTCNN detects zero faces with and without fullframe fallback."""
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"paths:\n  checkpoints: '{(tmp_path / 'ckpts').as_posix()}'\n"
        "model:\n  name: efficientnet_b0\n  image_size: 64\n",
        encoding="utf-8",
    )
    mock_mtcnn = MagicMock()
    mock_mtcnn.detect.return_value = (None, None)
    monkeypatch.setattr(DeepfakePredictor, "_mtcnn", mock_mtcnn)

    img = np.full((100, 100, 3), 128, dtype=np.uint8)

    # Without fallback -> unknown verdict
    pred_strict = DeepfakePredictor(config_path=str(cfg_path), fallback_fullframe=False)
    res_unknown = pred_strict.predict_image(img)
    assert res_unknown["verdict"] == "unknown"
    assert res_unknown["num_faces"] == 0
    assert "no_face_detected" in res_unknown["warnings"]

    # With fallback -> uses full image
    pred_fallback = DeepfakePredictor(config_path=str(cfg_path), fallback_fullframe=True)
    res_fallback = pred_fallback.predict_image(img)
    assert res_fallback["verdict"] in {"real", "fake"}
    assert res_fallback["num_faces"] == 1


def test_predictor_threshold_and_video_edge_cases(
    isolated_predictor: DeepfakePredictor,
    tmp_path: Path,
) -> None:
    """Verify threshold flips verdict and video edge cases raise/warn appropriately."""
    img_path = _write_sample_image(tmp_path / "sample.jpg")

    isolated_predictor.threshold = 0.0
    assert isolated_predictor.predict_image(img_path)["verdict"] == "fake"

    isolated_predictor.threshold = 1.0
    assert isolated_predictor.predict_image(img_path)["verdict"] == "real"

    with pytest.raises(FileNotFoundError):
        isolated_predictor.predict_video(tmp_path / "missing.mp4")

    with pytest.raises(ValueError, match="num_frames"):
        isolated_predictor.predict_video(img_path, num_frames=0)

    bad_vid = tmp_path / "corrupt.mp4"
    bad_vid.write_bytes(b"not a real video")
    with pytest.raises(RuntimeError):
        isolated_predictor.predict_video(bad_vid, num_frames=4)

    # Oversize warning check on a valid video
    vid_path = _write_sample_video(tmp_path / "tiny.mp4", n_frames=6)
    isolated_predictor.max_file_size_mb = 0
    res = isolated_predictor.predict_video(vid_path, num_frames=4, top_k=2)
    assert "oversize_file" in res["warnings"]
    assert len(res["per_frame_probs"]) == 4


def test_predictor_temporal_variant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify '+gru' temporal predictor runs video inference end-to-end."""
    cfg_path = tmp_path / "cfg_temporal.yaml"
    cfg_path.write_text(
        f"paths:\n  checkpoints: '{(tmp_path / 'ckpts').as_posix()}'\n"
        "model:\n  name: efficientnet_b0\n  image_size: 64\n",
        encoding="utf-8",
    )
    mock_mtcnn = MagicMock()
    mock_mtcnn.detect.return_value = (np.array([[10.0, 10.0, 90.0, 90.0]]), np.array([0.99]))
    monkeypatch.setattr(DeepfakePredictor, "_mtcnn", mock_mtcnn)

    vid_path = _write_sample_video(tmp_path / "clip.mp4", n_frames=6)
    predictor = DeepfakePredictor(config_path=str(cfg_path), model_name="efficientnet_b0+gru")
    res = predictor.predict_video(vid_path, num_frames=4, top_k=2)
    assert res["verdict"] in {"real", "fake"}
    assert len(res["per_frame_probs"]) == 4
    assert len(res["heatmaps"]) == 3  # top_k=2 + 1 average map


def test_full_pipeline_smoke_on_3_sample_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end smoke test across 3 sample files (2 images + 1 video):

    Sample/extract -> split (no leakage) -> DataLoader -> Train -> Checkpoint -> Predict -> Metrics.
    """
    set_seed(42, deterministic=False)

    # 1. Create 3 sample media files (2 images + 1 video)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    sample_real_img = _write_sample_image(raw_dir / "real_person.jpg", color=(190, 160, 140))
    sample_fake_img = _write_sample_image(raw_dir / "fake_person.jpg", color=(110, 170, 210))
    sample_video = _write_sample_video(raw_dir / "test_clip.mp4", n_frames=10)

    # 2. Sample video frames & extract face crops for all 3 files
    sampler = FrameSampler(num_frames=4)
    sampled_frames = sampler.sample(sample_video)
    assert len(sampled_frames) == 4

    extractor = FaceExtractor(backend="fullframe", crop_size=64, jpeg_quality=90)
    crops_dir = tmp_path / "processed"
    records = []

    # Add extracted frames from the 3 sample files plus synthetic extra videos so train/val/test all populate
    for idx, sf in enumerate(sampled_frames):
        face = extractor.extract_face(sf.image_rgb, frame_id=f"vid_f{idx}")
        assert face is not None
        out_path = crops_dir / "sample_video" / f"frame_{idx:03d}.jpg"
        extractor.save_crop(face.crop_rgb, out_path)
        records.append(
            {
                "video_id": "sample_video",
                "frame_path": str(out_path),
                "label": 1,
                "method": "deepfakes",
                "dataset": "custom",
                "frame_idx": idx,
            }
        )

    for vid_id, img_path, lbl, method in [
        ("sample_real_img", sample_real_img, 0, "youtube"),
        ("sample_fake_img", sample_fake_img, 1, "deepfakes"),
    ]:
        img_rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        face = extractor.extract_face(img_rgb, frame_id=vid_id)
        assert face is not None
        out_path = crops_dir / vid_id / "frame_000.jpg"
        extractor.save_crop(face.crop_rgb, out_path)
        records.append(
            {
                "video_id": vid_id,
                "frame_path": str(out_path),
                "label": lbl,
                "method": method,
                "dataset": "custom",
                "frame_idx": 0,
            }
        )

    # Add 5 extra minimal video records to allow non-empty train/val/test splits
    for extra_idx in range(5):
        vid_id = f"extra_vid_{extra_idx}"
        out_path = crops_dir / vid_id / "frame_000.jpg"
        extractor.save_crop(np.full((64, 64, 3), 100 + extra_idx * 20, dtype=np.uint8), out_path)
        records.append(
            {
                "video_id": vid_id,
                "frame_path": str(out_path),
                "label": extra_idx % 2,
                "method": "youtube" if extra_idx % 2 == 0 else "deepfakes",
                "dataset": "custom",
                "frame_idx": 0,
            }
        )

    df = pd.DataFrame(records)
    split_df = create_video_level_splits(
        df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42
    )
    verify_no_leakage(split_df)

    # 3. Build dataloaders & run 1-epoch training
    ckpt_dir = tmp_path / "checkpoints"
    log_dir = tmp_path / "logs"
    cfg = Config(
        {
            "project": {"seed": 42},
            "model": {"name": "efficientnet_b0", "image_size": 64},
            "data": {"crop_size": 64, "num_workers": 0, "pin_memory": False},
            "paths": {
                "checkpoints": str(ckpt_dir),
                "logs": str(log_dir),
                "metadata_csv": "unused.csv",
            },
            "training": {
                "epochs": 1,
                "batch_size": 2,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
                "loss": "bce",
                "optimizer": "adamw",
                "scheduler": "cosine",
                "mixed_precision": False,
                "gradient_clip_norm": 1.0,
                "early_stopping": {"patience": 2, "metric": "val_auc", "mode": "max"},
                "two_stage": {"enabled": False},
            },
            "augmentation": {},
        }
    )

    dataloaders, pos_weight = build_frame_dataloaders(
        cfg=cfg, splits=("train", "val", "test"), metadata=split_df, use_sampler=False
    )
    model = build_cnn_model("efficientnet_b0", pretrained=False)
    trainer = Trainer(
        model=model,
        cfg=cfg,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        pos_weight=pos_weight,
        device=torch.device("cpu"),
        checkpoint_dir=ckpt_dir,
        log_dir=log_dir,
        experiment_name="efficientnet_b0",
    )
    trainer.fit()

    best_ckpt = ckpt_dir / "efficientnet_b0_best.pt"
    last_ckpt = ckpt_dir / "efficientnet_b0_last.pt"
    assert last_ckpt.exists()
    if not best_ckpt.exists():
        last_ckpt.replace(best_ckpt)

    # Verify load_checkpoint restores weights cleanly
    loaded = load_checkpoint(best_ckpt, model=build_cnn_model("efficientnet_b0", pretrained=False))
    assert "model_state" in loaded

    # 4. Run end-to-end predictor inference on the 3 sample files
    pred_cfg_path = tmp_path / "pred_cfg.yaml"
    pred_cfg_path.write_text(
        f"paths:\n  checkpoints: '{ckpt_dir.as_posix()}'\n"
        "model:\n  name: efficientnet_b0\n  image_size: 64\n"
        "inference:\n  threshold: 0.5\n  temperature: 1.0\n  max_file_size_mb: 100\n",
        encoding="utf-8",
    )
    mock_mtcnn = MagicMock()
    mock_mtcnn.detect.return_value = (np.array([[10.0, 10.0, 100.0, 100.0]]), np.array([0.99]))
    monkeypatch.setattr(DeepfakePredictor, "_mtcnn", mock_mtcnn)

    predictor = DeepfakePredictor(config_path=str(pred_cfg_path), model_name="efficientnet_b0")
    res_real = predictor.predict_image(sample_real_img)
    res_fake = predictor.predict_image(sample_fake_img)
    res_vid = predictor.predict_video(sample_video, num_frames=4, top_k=2)

    for res in (res_real, res_fake, res_vid):
        assert res["verdict"] in {"real", "fake"}
        assert 0.0 <= res["fake_probability"] <= 1.0
        assert len(res["heatmaps"]) >= 1

    # 5. Compute evaluation metrics on the 3 predictions
    metrics = compute_binary_metrics(
        y_true=[0, 1, 1],
        y_prob=[
            res_real["fake_probability"],
            res_fake["fake_probability"],
            res_vid["fake_probability"],
        ],
        threshold=0.5,
    )
    assert "accuracy" in metrics and "roc_auc" in metrics
