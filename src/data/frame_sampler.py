"""Video frame sampling module for Deepfake Detection.

Evenly samples K frames from a video file using OpenCV, robustly handling
corrupt frames, variable frame rates, and short videos.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Optional cv2 import with clear error message if missing
try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

logger = logging.getLogger("deepfake_detector.data.frame_sampler")


@dataclass
class SampledFrame:
    """Container for a single sampled frame."""

    frame_idx: int
    timestamp_sec: float
    image_rgb: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return frame dimensions as (H, W, C)."""
        return self.image_rgb.shape


class FrameSampler:
    """Evenly samples K frames from a video file with corruption tolerance.

    Args:
        num_frames: Number of frames to sample evenly across video duration.
        seek_window: Number of neighboring frames to probe if a target frame is unreadable.
        pad_short_videos: If True and video has fewer than num_frames, repeat/pad to reach num_frames.
    """

    def __init__(
        self,
        num_frames: int = 30,
        seek_window: int = 5,
        pad_short_videos: bool = False,
    ) -> None:
        """Initialize sampler with target frame budget, seek window, and padding behavior."""
        if num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}")
        self.num_frames = num_frames
        self.seek_window = max(0, seek_window)
        self.pad_short_videos = pad_short_videos

    def sample(self, video_path: str | Path) -> list[SampledFrame]:
        """Sample frames evenly from the given video file.

        Args:
            video_path: Path to the video file (.mp4, .avi, etc.).

        Returns:
            List of SampledFrame containing (frame_idx, timestamp_sec, image_rgb).

        Raises:
            FileNotFoundError: If video_path does not exist.
            RuntimeError: If OpenCV is not installed or video cannot be opened.
        """
        path = Path(video_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Video file does not exist: {path}")

        if cv2 is None:
            raise RuntimeError(
                "OpenCV (cv2) is required for FrameSampler. "
                "Install it via: pip install opencv-python-headless"
            )

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {path}")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if fps <= 0.0 or np.isnan(fps):
                fps = 30.0  # safe default fallback

            # If total_frames reported by metadata is invalid, count frames manually or probe
            if total_frames <= 0:
                total_frames = self._count_readable_frames(cap)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            if total_frames <= 0:
                logger.warning("Video contains zero readable frames: %s", path)
                return []

            # Determine target indices
            target_indices = self._compute_target_indices(total_frames)

            sampled_frames: list[SampledFrame] = []
            for target_idx in target_indices:
                frame_rgb, actual_idx, ts = self._read_with_fallback(
                    cap, target_idx, total_frames, fps
                )
                if frame_rgb is not None:
                    sampled_frames.append(
                        SampledFrame(frame_idx=actual_idx, timestamp_sec=ts, image_rgb=frame_rgb)
                    )
                else:
                    logger.warning(
                        "Could not read frame around index %d in %s", target_idx, path.name
                    )

            # Optional padding for short videos to guarantee exactly num_frames
            if self.pad_short_videos and sampled_frames and len(sampled_frames) < self.num_frames:
                shortage = self.num_frames - len(sampled_frames)
                last_frame = sampled_frames[-1]
                for i in range(shortage):
                    sampled_frames.append(
                        SampledFrame(
                            frame_idx=last_frame.frame_idx + i + 1,
                            timestamp_sec=last_frame.timestamp_sec + (i + 1) / fps,
                            image_rgb=last_frame.image_rgb.copy(),
                        )
                    )

            return sampled_frames

        finally:
            cap.release()

    def _compute_target_indices(self, total_frames: int) -> list[int]:
        """Compute evenly spaced frame indices across total_frames."""
        if total_frames <= self.num_frames:
            return list(range(total_frames))
        return [int(round(idx)) for idx in np.linspace(0, total_frames - 1, self.num_frames)]

    def _read_with_fallback(
        self, cap: cv2.VideoCapture, target_idx: int, total_frames: int, fps: float
    ) -> tuple[np.ndarray | None, int, float]:
        """Attempt to read frame at target_idx; probe neighbors if corrupt."""
        probe_offsets = [0]
        for w in range(1, self.seek_window + 1):
            probe_offsets.extend([w, -w])

        for offset in probe_offsets:
            probe_idx = target_idx + offset
            if 0 <= probe_idx < total_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, probe_idx)
                ret, bgr_frame = cap.read()
                if ret and bgr_frame is not None and bgr_frame.size > 0:
                    rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                    msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                    timestamp = (msec / 1000.0) if msec > 0 else (probe_idx / fps)
                    return rgb_frame, probe_idx, float(timestamp)

        return None, target_idx, float(target_idx / fps)

    def _count_readable_frames(self, cap: cv2.VideoCapture) -> int:
        """Fallback counter for videos with corrupt headers missing frame count."""
        count = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            count += 1
        return count


def sample_frames_from_video(
    video_path: str | Path,
    num_frames: int = 30,
    seek_window: int = 5,
    pad_short_videos: bool = False,
) -> list[SampledFrame]:
    """Convenience function to evenly sample K frames from a video."""
    sampler = FrameSampler(
        num_frames=num_frames,
        seek_window=seek_window,
        pad_short_videos=pad_short_videos,
    )
    return sampler.sample(video_path)
