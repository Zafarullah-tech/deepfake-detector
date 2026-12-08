"""PyTorch Dataset implementations for Deepfake Detection.

Provides:
- FrameDataset: returns (image_tensor, label) for single-frame spatial CNN training.
- VideoDataset: returns (T x C x H x W tensor, label, video_id) for temporal RNN training,
  evenly sampling, truncating, or padding frames to sequence length T.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

logger = logging.getLogger("deepfake_detector.data.datasets")


class FrameDataset(Dataset):
    """PyTorch Dataset for single-frame spatial CNN training and evaluation.

    Returns:
        Tuple of (image_tensor: torch.FloatTensor of shape (3, H, W),
                  label: torch.FloatTensor of scalar value 0.0 or 1.0).
    """

    def __init__(
        self,
        metadata: pd.DataFrame | str | Path,
        split: str | None = None,
        transform: Callable | None = None,
    ) -> None:
        """Initialize FrameDataset.

        Args:
            metadata: Path to metadata CSV or a preloaded pandas DataFrame.
            split: Filter for 'train', 'val', or 'test'. If None, uses all rows.
            transform: Albumentations or callable transform applied to RGB image.
        """
        super().__init__()
        if isinstance(metadata, (str, Path)):
            p = Path(metadata)
            if not p.exists():
                raise FileNotFoundError(f"Metadata file not found: {p}")
            self.df = pd.read_csv(p)
        else:
            self.df = metadata.copy()

        if split is not None:
            if "split" not in self.df.columns:
                raise ValueError("Metadata DataFrame does not contain a 'split' column.")
            self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        self.transform = transform
        self.split = split

        if len(self.df) == 0:
            logger.warning("FrameDataset initialized with 0 samples (split=%s)", split)

    def __len__(self) -> int:
        """Return total number of cropped face samples in this split."""
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Load image at *idx*, apply transforms, and return (image_tensor, label_tensor)."""
        row = self.df.iloc[idx]
        img_path = Path(row["frame_path"])
        label = float(row["label"])

        img_rgb = self._load_image(img_path)

        if self.transform is not None:
            augmented = self.transform(image=img_rgb)
            img_tensor = augmented["image"]
        else:
            # Default fallback tensor conversion if no transform specified
            img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0

        label_tensor = torch.tensor(label, dtype=torch.float32)
        return img_tensor, label_tensor

    def _load_image(self, path: Path) -> np.ndarray:
        """Load an image file into an RGB numpy uint8 array."""
        if not path.is_file():
            logger.error("Image file not found: %s", path)
            # Return empty black image to prevent pipeline crash
            return np.zeros((224, 224, 3), dtype=np.uint8)

        if cv2 is not None:
            bgr = cv2.imread(str(path))
            if bgr is not None and bgr.size > 0:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Fallback to PIL
        try:
            with Image.open(path) as pil_img:
                return np.array(pil_img.convert("RGB"))
        except Exception as e:
            logger.error("Failed to load image %s with PIL: %s", path, e)
            return np.zeros((224, 224, 3), dtype=np.uint8)


class VideoDataset(Dataset):
    """PyTorch Dataset for temporal sequence models (LSTM / GRU).

    Aggregates per-frame face crops for each video and formats them into
    fixed-length video clips of shape (T, C, H, W).

    Returns:
        Tuple of (video_tensor: torch.FloatTensor of shape (T, 3, H, W),
                  label: torch.FloatTensor scalar 0.0 or 1.0,
                  video_id: str).
    """

    def __init__(
        self,
        metadata: pd.DataFrame | str | Path,
        split: str | None = None,
        sequence_length: int = 30,
        transform: Callable | None = None,
    ) -> None:
        """Initialize VideoDataset.

        Args:
            metadata: Path to metadata CSV or preloaded pandas DataFrame.
            split: Filter for 'train', 'val', or 'test'.
            sequence_length: Fixed number of frames T per clip (default 30).
            transform: Albumentations transform applied to each frame.
        """
        super().__init__()
        if isinstance(metadata, (str, Path)):
            p = Path(metadata)
            if not p.exists():
                raise FileNotFoundError(f"Metadata file not found: {p}")
            df = pd.read_csv(p)
        else:
            df = metadata.copy()

        if split is not None:
            if "split" not in df.columns:
                raise ValueError("Metadata DataFrame does not contain a 'split' column.")
            df = df[df["split"] == split].reset_index(drop=True)

        self.sequence_length = sequence_length
        self.transform = transform
        self.split = split

        # Group rows by video_id
        self.video_ids: list[str] = []
        self.video_records: dict[str, pd.DataFrame] = {}
        self.video_labels: dict[str, float] = {}

        for vid_id, group in df.groupby("video_id"):
            sort_col = "frame_idx" if "frame_idx" in group.columns else "timestamp_sec"
            sorted_group = group.sort_values(by=sort_col).reset_index(drop=True)
            self.video_ids.append(str(vid_id))
            self.video_records[str(vid_id)] = sorted_group
            self.video_labels[str(vid_id)] = float(sorted_group.iloc[0]["label"])

        logger.info(
            "VideoDataset initialized: %d unique videos (split=%s, T=%d frames)",
            len(self.video_ids),
            split,
            sequence_length,
        )

    def __len__(self) -> int:
        """Return number of unique videos in this split."""
        return len(self.video_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Sample/pad T frames for video *idx* and return (clip_tensor, label_tensor, video_id)."""
        vid_id = self.video_ids[idx]
        group = self.video_records[vid_id]
        label = self.video_labels[vid_id]
        num_available = len(group)

        # 1. Determine which frame rows to sample
        if num_available >= self.sequence_length:
            # Evenly sample T frames across the available sequence
            sample_indices = np.linspace(0, num_available - 1, self.sequence_length, dtype=int)
            sampled_rows = [group.iloc[i] for i in sample_indices]
        else:
            # Short sequence: take all available frames and repeat/pad the last frame
            sampled_rows = [group.iloc[i] for i in range(num_available)]
            shortage = self.sequence_length - num_available
            last_row = group.iloc[-1]
            for _ in range(shortage):
                sampled_rows.append(last_row)

        # 2. Load and transform each frame
        frame_tensors: list[torch.Tensor] = []
        for row in sampled_rows:
            img_path = Path(row["frame_path"])
            img_rgb = self._load_image(img_path)
            if self.transform is not None:
                augmented = self.transform(image=img_rgb)
                t = augmented["image"]
            else:
                t = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
            frame_tensors.append(t)

        # 3. Stack into (T, C, H, W) tensor
        video_tensor = torch.stack(frame_tensors, dim=0)
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return video_tensor, label_tensor, vid_id

    def _load_image(self, path: Path) -> np.ndarray:
        """Load an image file into an RGB numpy uint8 array."""
        if not path.is_file():
            logger.error("Image file not found: %s", path)
            return np.zeros((224, 224, 3), dtype=np.uint8)

        if cv2 is not None:
            bgr = cv2.imread(str(path))
            if bgr is not None and bgr.size > 0:
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        try:
            with Image.open(path) as pil_img:
                return np.array(pil_img.convert("RGB"))
        except Exception:
            return np.zeros((224, 224, 3), dtype=np.uint8)
