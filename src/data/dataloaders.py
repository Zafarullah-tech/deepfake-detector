"""DataLoader builders with class imbalance handling for Deepfake Detection.

Constructs PyTorch DataLoaders for FrameDataset and VideoDataset with:
- WeightedRandomSampler to balance real vs fake samples (e.g. FF++ 4:1 imbalance).
- Configurable batch size, num_workers, and pin_memory from YAML configs.
- Deterministic seeding with worker_init_fn and torch.Generator.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.datasets import FrameDataset, VideoDataset
from src.data.transforms import get_test_transforms, get_train_transforms, get_val_transforms
from src.utils.seed import seed_worker

logger = logging.getLogger("deepfake_detector.data.dataloaders")


def compute_sample_weights(labels: np.ndarray | pd.Series | list) -> tuple[torch.Tensor, float]:
    """Compute per-sample inverse frequency weights for WeightedRandomSampler.

    Args:
        labels: 1D array-like sequence of binary labels (0 for real, 1 for fake).

    Returns:
        Tuple of:
            - sample_weights: 1D FloatTensor of shape (N,) containing weights for each sample.
            - pos_weight: Scalar float ratio (N_real / N_fake) for nn.BCEWithLogitsLoss.
    """
    labels_arr = np.array(labels, dtype=int)
    num_samples = len(labels_arr)
    if num_samples == 0:
        return torch.empty(0, dtype=torch.float32), 1.0

    num_real = int((labels_arr == 0).sum())
    num_fake = int((labels_arr == 1).sum())

    # Avoid zero division
    w_real = (1.0 / num_real) if num_real > 0 else 1.0
    w_fake = (1.0 / num_fake) if num_fake > 0 else 1.0

    weights = np.where(labels_arr == 0, w_real, w_fake).astype(np.float32)
    sample_weights = torch.from_numpy(weights)

    pos_weight = float(num_real / num_fake) if (num_real > 0 and num_fake > 0) else 1.0
    return sample_weights, pos_weight


def build_frame_dataloaders(
    cfg: Any,
    splits: tuple[str, ...] = ("train", "val", "test"),
    metadata: pd.DataFrame | str | Path | None = None,
    use_sampler: bool = True,
) -> tuple[dict[str, DataLoader], float]:
    """Build PyTorch DataLoaders for single-frame CNN training from config.

    Args:
        cfg: Project configuration object.
        splits: Tuple of splits to build ('train', 'val', 'test').
        metadata: Optional DataFrame or CSV path override (defaults to cfg.paths.metadata_csv).
        use_sampler: Whether to use WeightedRandomSampler on the training set to counteract class imbalance.

    Returns:
        Tuple of:
            - dataloaders: Dict mapping split name to PyTorch DataLoader.
            - pos_weight: Positive class weight (num_real / num_fake) for BCEWithLogitsLoss.
    """
    if isinstance(metadata, pd.DataFrame):
        df = metadata.copy()
    else:
        csv_path = Path(metadata) if metadata is not None else Path(cfg.paths.metadata_csv)
        if not csv_path.exists():
            raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)

    image_size = int(cfg.model.get("image_size", cfg.data.get("crop_size", 224)))
    batch_size = int(cfg.training.get("batch_size", 32))
    num_workers = int(cfg.data.get("num_workers", 2))
    pin_memory = bool(cfg.data.get("pin_memory", torch.cuda.is_available()))
    seed = int(cfg.project.get("seed", 42))

    g = torch.Generator()
    g.manual_seed(seed)

    dataloaders: dict[str, DataLoader] = {}
    train_pos_weight = 1.0

    for split in splits:
        split_df = df[df["split"] == split].reset_index(drop=True)
        if len(split_df) == 0:
            logger.warning("Split '%s' contains 0 samples in metadata.", split)
            continue

        if split == "train":
            transform = get_train_transforms(image_size=image_size, cfg=cfg)
            dataset = FrameDataset(split_df, split=split, transform=transform)

            sampler: WeightedRandomSampler | None = None
            shuffle = True

            if use_sampler:
                sample_weights, train_pos_weight = compute_sample_weights(split_df["label"].values)
                if len(sample_weights) > 0:
                    sampler = WeightedRandomSampler(
                        weights=sample_weights,
                        num_samples=len(sample_weights),
                        replacement=True,
                    )
                    shuffle = False  # sampler is mutually exclusive with shuffle
                    logger.info(
                        "Applying WeightedRandomSampler to train loader (N=%d, pos_weight=%.3f)",
                        len(dataset),
                        train_pos_weight,
                    )

            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                worker_init_fn=seed_worker,
                generator=g,
                drop_last=len(dataset) > batch_size,
            )

        elif split == "val":
            transform = get_val_transforms(image_size=image_size, cfg=cfg)
            dataset = FrameDataset(split_df, split=split, transform=transform)
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=False,
            )

        else:  # test
            transform = get_test_transforms(image_size=image_size, cfg=cfg)
            dataset = FrameDataset(split_df, split=split, transform=transform)
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                drop_last=False,
            )

        dataloaders[split] = loader
        logger.info(
            "Built %s DataLoader: %d samples, %d batches (batch_size=%d, image_size=%d)",
            split,
            len(dataset),
            len(loader),
            batch_size,
            image_size,
        )

    return dataloaders, train_pos_weight


def build_video_dataloaders(
    cfg: Any,
    splits: tuple[str, ...] = ("train", "val", "test"),
    metadata: pd.DataFrame | str | Path | None = None,
    use_sampler: bool = True,
) -> tuple[dict[str, DataLoader], float]:
    """Build PyTorch DataLoaders for temporal sequence models from config.

    Returns:
        Tuple of (dataloaders_dict, pos_weight).
    """
    if isinstance(metadata, pd.DataFrame):
        df = metadata.copy()
    else:
        csv_path = Path(metadata) if metadata is not None else Path(cfg.paths.metadata_csv)
        if not csv_path.exists():
            raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)

    image_size = int(cfg.model.get("image_size", cfg.data.get("crop_size", 224)))
    sequence_length = int(cfg.data.get("frames_per_video", 30))
    # Video clips (B, T, C, H, W) require smaller batch size to avoid GPU Out Of Memory
    batch_size = max(1, int(cfg.training.get("batch_size", 16)) // 4)
    num_workers = int(cfg.data.get("num_workers", 2))
    pin_memory = bool(cfg.data.get("pin_memory", torch.cuda.is_available()))
    seed = int(cfg.project.get("seed", 42))

    g = torch.Generator()
    g.manual_seed(seed)

    dataloaders: dict[str, DataLoader] = {}
    train_pos_weight = 1.0

    for split in splits:
        split_df = df[df["split"] == split].reset_index(drop=True)
        if len(split_df) == 0:
            continue

        if split == "train":
            transform = get_train_transforms(image_size=image_size, cfg=cfg)
            dataset = VideoDataset(
                split_df, split=split, sequence_length=sequence_length, transform=transform
            )

            sampler: WeightedRandomSampler | None = None
            shuffle = True

            if use_sampler and len(dataset) > 0:
                video_labels = [dataset.video_labels[vid] for vid in dataset.video_ids]
                sample_weights, train_pos_weight = compute_sample_weights(video_labels)
                sampler = WeightedRandomSampler(
                    weights=sample_weights,
                    num_samples=len(sample_weights),
                    replacement=True,
                )
                shuffle = False

            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                worker_init_fn=seed_worker,
                generator=g,
            )

        else:
            transform = get_val_transforms(image_size=image_size, cfg=cfg)
            dataset = VideoDataset(
                split_df, split=split, sequence_length=sequence_length, transform=transform
            )
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )

        dataloaders[split] = loader
        logger.info(
            "Built video %s DataLoader: %d clips, %d batches (batch_size=%d, T=%d)",
            split,
            len(dataset),
            len(loader),
            batch_size,
            sequence_length,
        )

    return dataloaders, train_pos_weight
