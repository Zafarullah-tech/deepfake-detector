"""Deepfake inference API.

Provides a high‑level ``DeepfakePredictor`` class used by the Streamlit app and
optional FastAPI wrapper. The class encapsulates model loading, preprocessing,
face detection, Grad‑CAM generation and post‑processing (thresholding, temperature
 scaling).

All heavy objects (model, face detector, Grad‑CAM) are cached as class‑level
singletons to avoid re‑initialisation on every request.
"""

from __future__ import annotations

import os
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN

from src.explainability import (
    GradCAM,
    generate_frame_heatmaps,
    get_target_layer,
    overlay_heatmap,
)
from src.models.cnn import build_cnn_model
from src.models.temporal import TemporalModel  # type: ignore  # placeholder if exists
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.device import get_device

logger = __import__("logging").getLogger(__name__)


class DeepfakePredictor:
    """High‑level predictor for images and videos.

    The class is deliberately lightweight – it loads the model once and re‑uses
    it for subsequent calls.  Configuration is read from ``configs/default.yaml``
    (or a custom path passed to ``init``).  The predictor returns a dictionary
    that matches the specification required by the UI.
    """

    _mtcnn: MTCNN | None = None

    def __init__(
        self,
        config_path: str = "configs/default.yaml",
        model_name: str | None = None,
        threshold: float | None = None,
        fallback_fullframe: bool = True,
    ) -> None:
        """Initialize configuration, model weights, face detector, and Grad-CAM hooks."""
        self.cfg = load_config(config_path)
        raw_model = model_name or getattr(self.cfg, "model", {}).get("name", "efficientnet_b0")
        if "+gru" in raw_model.lower():
            self.model_name = raw_model.lower().replace("+gru", "").strip()
            self.use_temporal = True
            self.rnn_type = "GRU"
        elif "+lstm" in raw_model.lower():
            self.model_name = raw_model.lower().replace("+lstm", "").strip()
            self.use_temporal = True
            self.rnn_type = "LSTM"
        else:
            self.model_name = raw_model
            self.use_temporal = getattr(self.cfg, "temporal", {}).get("enabled", False)
            self.rnn_type = "GRU"

        self.threshold: float = (
            threshold
            if threshold is not None
            else getattr(self.cfg, "inference", {}).get("threshold", 0.5)
        )
        self.temperature: float = getattr(self.cfg, "inference", {}).get("temperature", 1.0)
        self.max_file_size_mb: int = getattr(self.cfg, "inference", {}).get("max_file_size_mb", 200)
        self.fallback_fullframe = fallback_fullframe
        self._init_device()
        self._load_model()
        self._init_face_detector()
        self._init_gradcam()

    # ---------------------------------------------------------------------
    # Initialisation helpers
    # ---------------------------------------------------------------------
    def _init_device(self) -> None:
        """Select CUDA, MPS, or CPU inference device and apply CPU thread settings."""
        self._device = get_device("auto")
        if self._device.type == "cpu":
            raw_threads = os.environ.get("TORCH_NUM_THREADS")
            if raw_threads and raw_threads.isdigit():
                torch.set_num_threads(max(1, int(raw_threads)))
        logger.info("Inference device: %s", self._device)

    def _maybe_download_checkpoint(self, ckpt_dir: Path, target_name: str) -> Path | None:
        """Optionally download model weights at startup from URL or Hugging Face Hub."""
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        dest_path = ckpt_dir / target_name

        # Option 1: Direct URL override (e.g. GitHub Release or S3 presigned link)
        direct_url = os.environ.get("DFD_CHECKPOINT_URL")
        if direct_url:
            tmp_path = dest_path.with_suffix(".pt.tmp")
            try:
                logger.info("Downloading checkpoint from DFD_CHECKPOINT_URL to %s", dest_path)
                urllib.request.urlretrieve(direct_url, str(tmp_path))
                tmp_path.replace(dest_path)
                return dest_path
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                logger.warning("Failed to download checkpoint from DFD_CHECKPOINT_URL: %s", exc)

        # Option 2: Hugging Face Hub repository (LFS-hosted weights)
        hf_repo = os.environ.get("DFD_HF_REPO_ID")
        if hf_repo:
            try:
                from huggingface_hub import hf_hub_download

                logger.info("Downloading %s from Hugging Face Hub repo %s", target_name, hf_repo)
                downloaded = hf_hub_download(
                    repo_id=hf_repo,
                    filename=target_name,
                    local_dir=str(ckpt_dir),
                    token=os.environ.get("HF_TOKEN"),
                )
                return Path(downloaded)
            except Exception as exc:
                logger.warning("Failed to download checkpoint from HF Hub (%s): %s", hf_repo, exc)

        return None

    def _load_model(self) -> None:
        """Instantiate spatial/temporal architecture and restore best available checkpoint."""
        # Build spatial backbone
        spatial = build_cnn_model(model_name=self.model_name, pretrained=False, num_classes=1)
        # Search for exact or latest timestamped checkpoint
        ckpt_dir = Path(self.cfg.paths.checkpoints)
        ckpt_path = ckpt_dir / f"{self.model_name}_best.pt"
        if not ckpt_path.exists():
            from src.utils.checkpoint import latest_checkpoint

            found = latest_checkpoint(ckpt_dir, f"{self.model_name}*best*.pt")
            if found:
                ckpt_path = found
            else:
                found_any = latest_checkpoint(ckpt_dir, f"{self.model_name}*.pt")
                if found_any:
                    ckpt_path = found_any

        # Attempt startup download if weights are neither mounted nor baked in
        if not ckpt_path.exists():
            downloaded = self._maybe_download_checkpoint(ckpt_dir, f"{self.model_name}_best.pt")
            if downloaded is not None and downloaded.exists():
                ckpt_path = downloaded

        if not ckpt_path.exists():
            warnings.warn(
                f"Checkpoint not found in {ckpt_dir} for {self.model_name}, using untrained weights.",
                stacklevel=2,
            )
        else:
            logger.info("Loading model weights from: %s", ckpt_path)
            load_checkpoint(ckpt_path, model=spatial, map_location=self._device)

        if self.use_temporal:
            temporal = TemporalModel(
                spatial_backbone=spatial,
                hidden_dim=128,
                rnn_type=self.rnn_type,
            )
            self.model = temporal.to(self._device)
        else:
            self.model = spatial.to(self._device)
        self.model.eval()
        logger.info("Model %s loaded and ready for inference.", self.model_name)

    def _init_face_detector(self) -> None:
        """Lazily create a shared MTCNN face detector instance."""
        if DeepfakePredictor._mtcnn is None:
            DeepfakePredictor._mtcnn = MTCNN(
                select_largest=True, post_process=False, keep_all=False
            )
        self.mtcnn = DeepfakePredictor._mtcnn

    def _init_gradcam(self) -> None:
        """Bind Grad-CAM hooks to the active model's final convolution layer."""
        target_layer = get_target_layer(self.model_name, self.model)
        self.gradcam = GradCAM(self.model, target_layer)

    # ---------------------------------------------------------------------
    # Core utilities
    # ---------------------------------------------------------------------
    @staticmethod
    def _read_image(source: str | Path | np.ndarray) -> np.ndarray:
        """Load an image path or normalize an RGB/RGBA/grayscale NumPy array."""
        if isinstance(source, (str, Path)):
            img_path = Path(source)
            if not img_path.is_file():
                raise FileNotFoundError(f"Image not found or unreadable: {source}")
            img = cv2.imread(str(img_path))
            if img is None:
                raise FileNotFoundError(f"Image not found or unreadable: {source}")
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if isinstance(source, np.ndarray):
            if source.size == 0:
                raise ValueError("Input image array is empty.")
            if source.ndim == 2:
                return cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
            if source.ndim == 3 and source.shape[2] == 4:
                return cv2.cvtColor(source, cv2.COLOR_RGBA2RGB)
            if source.ndim == 3 and source.shape[2] == 3:
                return source
            raise ValueError(f"Unsupported image array shape: {source.shape}")
        raise TypeError("Unsupported image source type")

    def _detect_faces(self, img: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
        """Detect faces and return cropped RGB patches with bounding boxes.

        Returns a list of ``(crop, (x, y, w, h))``. If no faces are detected,
        gracefully falls back to the full image when ``fallback_fullframe`` is True.
        """
        if img.size == 0:
            return []
        results: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        try:
            boxes, _ = self.mtcnn.detect(img)
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
                    crop = img[y1:y2, x1:x2]
                    if crop.size > 0 and (x2 > x1) and (y2 > y1):
                        results.append((crop, (x1, y1, x2 - x1, y2 - y1)))
        except Exception as e:
            logger.warning("Face detection failed: %s", e)

        if not results and self.fallback_fullframe and img.size > 0:
            h, w = img.shape[:2]
            results.append((img, (0, 0, w, h)))

        return results

    def _preprocess_crop(self, crop: np.ndarray) -> torch.Tensor:
        """Resize, normalize and convert a face crop to a tensor.
        Normalization uses ImageNet stats.
        """
        cfg_size = int(getattr(self.cfg.model, "image_size", 224))
        target_size = 299 if "xception" in self.model_name.lower() and cfg_size == 224 else cfg_size
        img_resized = cv2.resize(crop, (target_size, target_size))
        img_float = img_resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_norm = (img_float - mean) / std
        tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        return tensor.to(self._device)

    @staticmethod
    def _apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
        """Scale raw logits by calibration temperature (> 0)."""
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if temperature == 1.0:
            return logits
        return logits / temperature

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def predict_image(self, path_or_array: str | Path | np.ndarray) -> dict[str, Any]:
        """Predict on a single image.

        Returns a dictionary with keys:
        ``verdict``, ``fake_probability``, ``confidence``, ``per_frame_probs``
        (single‑element list), ``timestamps`` (``[0]``), ``face_crops`` (list of
        RGB arrays), ``heatmaps`` (list of RGB overlays, one per crop),
        ``inference_time_ms``, ``model_name`` and ``warnings``.
        """
        start = time.time()
        warnings_list: list[str] = []
        img = self._read_image(path_or_array)
        face_info = self._detect_faces(img)
        if not face_info:
            warnings_list.append("no_face_detected")
            return {
                "verdict": "unknown",
                "label": "UNKNOWN",
                "fake_prob": None,
                "fake_probability": None,
                "confidence": None,
                "num_faces": 0,
                "per_frame_probs": [],
                "timestamps": [],
                "face_crops": [],
                "heatmaps": [],
                "inference_time_ms": int((time.time() - start) * 1000),
                "model_name": self.model_name,
                "warnings": warnings_list,
            }
        crops, boxes = zip(*face_info, strict=True)  # type: ignore
        tensors = torch.cat([self._preprocess_crop(c) for c in crops])  # (N, C, H, W)
        with torch.no_grad():
            logits = self.model(tensors)
            logits = self._apply_temperature(logits, self.temperature)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
        # For multiple faces we average the probabilities for the final verdict
        avg_prob = float(np.mean(probs))
        verdict = "fake" if avg_prob >= self.threshold else "real"
        # Generate heatmaps for each face crop
        heatmaps = []
        for i, tensor in enumerate(tensors):
            cam = self.gradcam.generate_cam(tensor.unsqueeze(0))
            heatmap = overlay_heatmap(crops[i], cam)  # matching crop
            heatmaps.append(heatmap)
        conf = avg_prob if verdict == "fake" else (1.0 - avg_prob)
        result = {
            "verdict": verdict,
            "label": verdict.upper(),
            "fake_prob": avg_prob,
            "fake_probability": avg_prob,
            "confidence": conf,
            "num_faces": len(crops),
            "per_frame_probs": probs.tolist(),
            "timestamps": [0],
            "face_crops": [c for c in crops],
            "heatmaps": heatmaps,
            "inference_time_ms": int((time.time() - start) * 1000),
            "model_name": self.model_name,
            "warnings": warnings_list,
        }
        return result

    def predict_video(
        self,
        video_path: str | Path,
        num_frames: int = 30,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Predict on a video file.

        *Samples* ``num_frames`` uniformly from the video (or all frames if the
        video is shorter). Returns a dictionary similar to ``predict_image`` but
        with per‑frame probabilities, timestamps, a list of face crops for each
        sampled frame and heat‑maps for the ``top_k`` most suspicious frames plus
        an averaged heat‑map.
        """
        if num_frames <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}")
        start = time.time()
        warnings_list: list[str] = []
        video_path = Path(video_path)
        if not video_path.is_file():
            raise FileNotFoundError(str(video_path))
        if video_path.stat().st_size > self.max_file_size_mb * 1024 * 1024:
            warnings_list.append("oversize_file")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open video {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            raise RuntimeError("Video contains no frames")
        # Determine frame indices to sample uniformly
        indices = np.linspace(0, total_frames - 1, min(num_frames, total_frames), dtype=int)
        frames: list[np.ndarray] = []
        timestamps: list[float] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                continue
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timestamps.append(idx / fps)
        cap.release()
        if not frames:
            warnings_list.append("no_frames_extracted")
            return {
                "verdict": "unknown",
                "label": "UNKNOWN",
                "fake_prob": None,
                "fake_probability": None,
                "confidence": None,
                "num_faces": 0,
                "frame_scores": [],
                "per_frame_probs": [],
                "timestamps": [],
                "face_crops": [],
                "heatmaps": [],
                "inference_time_ms": int((time.time() - start) * 1000),
                "model_name": self.model_name,
                "warnings": warnings_list,
            }
        # Process each frame – we reuse the image pipeline
        all_probs: list[float] = []
        all_crops: list[np.ndarray] = []
        for img in frames:
            face_info = self._detect_faces(img)
            if not face_info:
                warnings_list.append("frame_no_face")
                all_probs.append(0.0)  # treat as real for aggregation
                continue
            crops, _ = zip(*face_info, strict=True)  # type: ignore
            tensor = torch.cat([self._preprocess_crop(c) for c in crops])
            with torch.no_grad():
                logits = self.model(tensor)
                logits = self._apply_temperature(logits, self.temperature)
                probs = torch.sigmoid(logits).cpu().numpy().flatten()
            # Average across faces in the frame
            avg_prob = float(np.mean(probs))
            all_probs.append(avg_prob)
            all_crops.append(crops[0])  # keep first crop for heatmap visualisation
        # Generate heatmaps for top-k suspicious frames and an averaged map
        frame_tensors = [self._preprocess_crop(c).squeeze(0) for c in all_crops]
        if self.use_temporal and frame_tensors:
            seq_tensor = torch.stack(frame_tensors).unsqueeze(0).to(self._device)
            with torch.no_grad():
                seq_logits = self.model(seq_tensor)
                seq_logits = self._apply_temperature(seq_logits, self.temperature)
                video_prob = float(torch.sigmoid(seq_logits).item())
        elif frame_tensors and all_probs:
            video_prob = float(np.mean(all_probs))
        else:
            return {
                "verdict": "unknown",
                "label": "UNKNOWN",
                "fake_prob": None,
                "fake_probability": None,
                "confidence": None,
                "num_faces": 0,
                "frame_scores": [],
                "per_frame_probs": [],
                "timestamps": timestamps,
                "face_crops": [],
                "heatmaps": [],
                "inference_time_ms": int((time.time() - start) * 1000),
                "model_name": self.model_name,
                "warnings": warnings_list,
            }
        verdict = "fake" if video_prob >= self.threshold else "real"
        if frame_tensors:
            topk_hm, avg_hm = generate_frame_heatmaps(
                model=self.model,
                frames=frame_tensors,
                top_k=top_k,
                device=self._device,
            )
            # Convert CAMs to RGB overlays using the corresponding crops
            heatmaps = [overlay_heatmap(all_crops[i], hm) for i, hm in enumerate(topk_hm)]
            heatmaps.append(overlay_heatmap(all_crops[0], avg_hm))
        else:
            heatmaps = []
        conf = video_prob if verdict == "fake" else (1.0 - video_prob)
        return {
            "verdict": verdict,
            "label": verdict.upper(),
            "fake_prob": video_prob,
            "fake_probability": video_prob,
            "confidence": conf,
            "num_faces": len(all_crops),
            "frame_scores": all_probs,
            "per_frame_probs": all_probs,
            "timestamps": timestamps,
            "face_crops": all_crops,
            "heatmaps": heatmaps,
            "inference_time_ms": int((time.time() - start) * 1000),
            "model_name": self.model_name,
            "warnings": warnings_list,
        }


# Example usage (for manual debugging only)
if __name__ == "__main__":
    predictor = DeepfakePredictor()
    img_res = predictor.predict_image("sample.jpg")
    print(img_res)
    # video_res = predictor.predict_video("sample.mp4")
    # print(video_res)
