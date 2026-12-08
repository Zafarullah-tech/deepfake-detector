"""Face detection and extraction module for Deepfake Detection.

Supports MTCNN (facenet-pytorch), MediaPipe Face Detection, and OpenCV Haar/DNN,
selecting the largest detected face, applying a configurable margin, resizing,
and saving high-quality face crops.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

logger = logging.getLogger("deepfake_detector.data.face_extractor")


@dataclass
class ExtractedFace:
    """Container for an extracted face crop and its metadata."""

    crop_rgb: np.ndarray
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original frame coordinates
    confidence: float
    detector: str
    original_size: tuple[int, int]  # (height, width) of input frame


class FaceExtractor:
    """Extracts, crops, and resizes the largest face from images or video frames.

    Args:
        backend: Detector backend - 'mtcnn', 'mediapipe', 'opencv', or 'fullframe'.
        crop_size: Output square resolution in pixels (e.g. 224 for EfficientNet, 299 for Xception).
        margin: Fraction of face width/height added to each side (e.g. 0.25 -> 1.5x bounding box).
        min_face_size: Minimum face dimension (in pixels) in the original frame to accept.
        min_confidence: Minimum detection confidence score to accept.
        device: 'cuda', 'cpu', or 'auto'.
        jpeg_quality: Quality factor when saving crops to disk (1-100).
    """

    def __init__(
        self,
        backend: str = "mtcnn",
        crop_size: int = 224,
        margin: float = 0.25,
        min_face_size: int = 60,
        min_confidence: float = 0.90,
        device: str = "auto",
        jpeg_quality: int = 95,
    ) -> None:
        """Configure face extraction settings and initialize the detector backend."""
        self.backend = backend.lower()
        self.crop_size = crop_size
        self.margin = max(0.0, margin)
        self.min_face_size = min_face_size
        self.min_confidence = min_confidence
        self.device = self._resolve_device(device)
        self.jpeg_quality = jpeg_quality

        self._detector: Any = None
        self._init_detector()

    def _resolve_device(self, device_str: str) -> str:
        """Resolve 'auto' to 'cuda' if available else 'cpu'."""
        if device_str != "auto":
            return device_str
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _init_detector(self) -> None:
        """Initialize the selected face detector."""
        if self.backend == "mtcnn":
            try:
                from facenet_pytorch import MTCNN

                self._detector = MTCNN(
                    image_size=self.crop_size,
                    margin=0,  # We handle custom margin ourselves for precise boundary control
                    min_face_size=max(20, self.min_face_size // 2),
                    thresholds=[0.6, 0.7, 0.7],
                    factor=0.709,
                    post_process=False,
                    device=self.device,
                    keep_all=True,
                )
                logger.info("Initialized MTCNN detector on device: %s", self.device)
            except ImportError:
                logger.warning(
                    "facenet-pytorch not installed. Falling back to OpenCV detector backend."
                )
                self.backend = "opencv"
                self._init_opencv_detector()

        elif self.backend == "mediapipe":
            try:
                import mediapipe as mp

                self._detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=1,  # 1 for full-range (within 5 meters), 0 for short-range
                    min_detection_confidence=self.min_confidence,
                )
                logger.info("Initialized MediaPipe FaceDetection backend.")
            except ImportError:
                logger.warning("mediapipe not installed. Falling back to OpenCV detector backend.")
                self.backend = "opencv"
                self._init_opencv_detector()

        elif self.backend == "opencv":
            self._init_opencv_detector()

        elif self.backend == "fullframe":
            logger.info("Initialized fullframe mode (crops center/full frame without detector).")
            self._detector = None
        else:
            raise ValueError(f"Unknown face detector backend: {self.backend}")

    def _init_opencv_detector(self) -> None:
        """Initialize OpenCV Haar cascade face detector as fallback."""
        if cv2 is None:
            logger.warning("OpenCV not installed; using fullframe dummy extractor.")
            self.backend = "fullframe"
            return
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._detector = cv2.CascadeClassifier(cascade_path)
        logger.info("Initialized OpenCV Haar Cascade face detector.")

    def extract_face(
        self, frame_rgb: np.ndarray, frame_id: str | None = None
    ) -> ExtractedFace | None:
        """Detect and extract the largest face from an RGB frame.

        Args:
            frame_rgb: RGB image as numpy uint8 array (H, W, 3).
            frame_id: Optional identifier for logging purposes.

        Returns:
            ExtractedFace object or None if no valid face found.
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return None

        h, w = frame_rgb.shape[:2]

        if self.backend == "fullframe":
            crop = self._resize_rgb(frame_rgb, self.crop_size)
            return ExtractedFace(
                crop_rgb=crop,
                bbox=(0, 0, w, h),
                confidence=1.0,
                detector="fullframe",
                original_size=(h, w),
            )

        boxes, confidences = self._detect_raw_boxes(frame_rgb)
        if not boxes:
            log_id = frame_id if frame_id else "unnamed_frame"
            logger.warning("No face detected in frame: %s (resolution: %dx%d)", log_id, w, h)
            return None

        # Filter by minimum confidence & select largest face by bounding box area
        best_box: tuple[int, int, int, int] | None = None
        best_conf: float = 0.0
        best_area: float = 0.0

        for box, conf in zip(boxes, confidences, strict=True):
            if conf < self.min_confidence:
                continue
            x1, y1, x2, y2 = box
            box_w = max(0, x2 - x1)
            box_h = max(0, y2 - y1)
            if min(box_w, box_h) < self.min_face_size:
                continue
            area = float(box_w * box_h)
            if area > best_area:
                best_area = area
                best_box = box
                best_conf = conf

        if best_box is None:
            log_id = frame_id if frame_id else "unnamed_frame"
            logger.warning("Faces found but none met size/confidence thresholds in: %s", log_id)
            return None

        # Apply configurable margin
        x1_m, y1_m, x2_m, y2_m = self.apply_margin(best_box, w, h, self.margin)

        # Crop face region
        cropped = frame_rgb[y1_m:y2_m, x1_m:x2_m]
        if cropped.size == 0:
            return None

        resized_crop = self._resize_rgb(cropped, self.crop_size)

        return ExtractedFace(
            crop_rgb=resized_crop,
            bbox=(x1_m, y1_m, x2_m, y2_m),
            confidence=best_conf,
            detector=self.backend,
            original_size=(h, w),
        )

    def _detect_raw_boxes(
        self, frame_rgb: np.ndarray
    ) -> tuple[list[tuple[int, int, int, int]], list[float]]:
        """Run the chosen backend detector and return [(x1, y1, x2, y2)], [confidence]."""
        boxes: list[tuple[int, int, int, int]] = []
        confidences: list[float] = []
        h, w = frame_rgb.shape[:2]

        if self.backend == "mtcnn":
            pil_img = Image.fromarray(frame_rgb)
            try:
                raw_boxes, raw_probs = self._detector.detect(pil_img)
                if raw_boxes is not None:
                    for b, p in zip(raw_boxes, raw_probs, strict=True):
                        if p is not None and not np.isnan(p):
                            boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
                            confidences.append(float(p))
            except Exception as e:
                logger.error("MTCNN detection failed: %s", e)

        elif self.backend == "mediapipe":
            try:
                results = self._detector.process(frame_rgb)
                if results and results.detections:
                    for det in results.detections:
                        conf = det.score[0] if det.score else 1.0
                        loc = det.location_data.relative_bounding_box
                        x1 = int(loc.xmin * w)
                        y1 = int(loc.ymin * h)
                        box_w = int(loc.width * w)
                        box_h = int(loc.height * h)
                        boxes.append((x1, y1, x1 + box_w, y1 + box_h))
                        confidences.append(float(conf))
            except Exception as e:
                logger.error("MediaPipe detection failed: %s", e)

        elif self.backend == "opencv":
            if self._detector is not None and cv2 is not None:
                gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
                raw = self._detector.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(self.min_face_size, self.min_face_size),
                )
                for x, y, bw, bh in raw:
                    boxes.append((int(x), int(y), int(x + bw), int(y + bh)))
                    confidences.append(1.0)  # Haar does not return normalized probabilities

        return boxes, confidences

    @staticmethod
    def apply_margin(
        bbox: tuple[int, int, int, int], frame_w: int, frame_h: int, margin: float
    ) -> tuple[int, int, int, int]:
        """Expands bounding box by margin fraction on each side without exceeding frame limits."""
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1

        dx = int(round(bw * margin))
        dy = int(round(bh * margin))

        x1_m = max(0, x1 - dx)
        y1_m = max(0, y1 - dy)
        x2_m = min(frame_w, x2 + dx)
        y2_m = min(frame_h, y2 + dy)

        return x1_m, y1_m, x2_m, y2_m

    def _resize_rgb(self, img_rgb: np.ndarray, target_size: int) -> np.ndarray:
        """Resize RGB numpy array to (target_size, target_size)."""
        if cv2 is not None:
            return cv2.resize(img_rgb, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        # PIL fallback if cv2 not available
        pil_img = Image.fromarray(img_rgb)
        resized = pil_img.resize((target_size, target_size), Image.Resampling.BICUBIC)
        return np.array(resized)

    def save_crop(self, crop_rgb: np.ndarray, save_path: str | Path) -> None:
        """Save face crop as JPG with high quality."""
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.fromarray(crop_rgb)
        img.save(str(path), format="JPEG", quality=self.jpeg_quality)
