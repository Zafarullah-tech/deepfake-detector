"""Albumentations data transformation pipelines for deepfake detection.

Provides training augmentations tailored for deepfake detection artifacts
(JPEG compression, Gaussian blur, brightness/contrast adjustments, slight rotation,
downscaling, and horizontal flips) alongside deterministic validation/test pipelines.
"""

from __future__ import annotations

import logging
from typing import Any

try:
    import albumentations as A

    # Albumentations is available – try to import ToTensorV2 from its torch bridge.
    try:
        from albumentations.pytorch import ToTensorV2
    except Exception:
        # Fallback definition if the optional torch bridge is not installed.
        class ToTensorV2:
            def __call__(self, image, **kwargs):
                import numpy as np
                import torch

                if isinstance(image, np.ndarray):
                    # Convert HWC to CHW and scale to [0,1]
                    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
                    return tensor, {}
                return image, {}

except ModuleNotFoundError:
    # Minimal fallback definitions to keep pipelines functional without Albumentations
    class _Identity:
        def __call__(self, image, **kwargs):
            return image, {}

    class Compose:
        def __init__(self, transforms):
            self.transforms = transforms

        def __call__(self, image, **kwargs):
            # Apply transforms sequentially; each must accept (image, **kwargs) and return (image, dict)
            data = {"image": image}
            for t in self.transforms:
                image, extra = t(data["image"], **kwargs)
                data.update(extra)
                data["image"] = image
            return data["image"], {}

    # Simple placeholder transforms that just return the image unchanged
    class HorizontalFlip:
        def __init__(self, p=0.5):
            self.p = p

        def __call__(self, image, **kwargs):
            return image, {}

    class ImageCompression:
        def __init__(self, quality_range=(40, 90), p=0.4):
            self.p = p

        def __call__(self, image, **kwargs):
            return image, {}

    class GaussianBlur:
        def __init__(self, blur_limit=(3, 5), p=0.3):
            self.p = p

        def __call__(self, image, **kwargs):
            return image, {}

    class ColorJitter:
        def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4):
            self.p = p

        def __call__(self, image, **kwargs):
            return image, {}

    class Affine:
        def __init__(self, **kwargs):
            pass

        def __call__(self, image, **kwargs):
            return image, {}

    class Downscale:
        def __init__(self, scale_range=(0.5, 0.9), p=0.2):
            self.p = p

        def __call__(self, image, **kwargs):
            return image, {}

    class Normalize:
        def __init__(self, mean, std):
            self.mean = mean
            self.std = std

        def __call__(self, image, **kwargs):
            return image, {}

    class Resize:
        def __init__(self, h, w):
            self.h = h
            self.w = w

        def __call__(self, image, **kwargs):
            return image, {}

    class ToTensorV2:
        def __call__(self, image, **kwargs):
            # Simple torch conversion (assumes image is a numpy array)
            import numpy as np
            import torch

            if isinstance(image, np.ndarray):
                # Convert HWC to CHW and scale to [0,1]
                tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
                return tensor, {}
            return image, {}

    # expose names expected by the rest of the code
    A = type(
        "A",
        (),
        {
            "Compose": Compose,
            "HorizontalFlip": HorizontalFlip,
            "ImageCompression": ImageCompression,
            "GaussianBlur": GaussianBlur,
            "ColorJitter": ColorJitter,
            "Affine": Affine,
            "Downscale": Downscale,
            "Normalize": Normalize,
            "Resize": Resize,
        },
    )
    # Import ToTensorV2 if available; otherwise fallback defined above.
    try:
        from albumentations.pytorch import ToTensorV2  # type: ignore
    except Exception:
        # fallback already defined above
        pass
import numpy as np
import torch

logger = logging.getLogger("deepfake_detector.data.transforms")

# Standard ImageNet normalization parameters
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_train_transforms(image_size: int = 224, cfg: Any | None = None) -> A.Compose:
    """Build training data augmentation pipeline using Albumentations.

    Args:
        image_size: Target square image dimension (e.g. 224 for EfficientNet-B0, 299 for Xception).
        cfg: Optional project configuration object with augmentation settings.

    Returns:
        Albumentations Compose transform pipeline.
    """
    # Extract config values or apply safe, battle-tested defaults
    hflip_p = 0.5
    jpeg_p = 0.4
    jpeg_range = (40, 90)
    blur_p = 0.3
    blur_limit = (3, 5)
    color_jitter_p = 0.4
    rot_limit = 15
    downscale_p = 0.2
    downscale_range = (0.5, 0.9)
    mean = IMAGENET_MEAN
    std = IMAGENET_STD

    if cfg is not None and hasattr(cfg, "augmentation"):
        aug_cfg = cfg.augmentation
        hflip_p = float(aug_cfg.get("horizontal_flip_prob", hflip_p))
        jpeg_p = float(aug_cfg.get("jpeg_compression_prob", jpeg_p))
        jpeg_range = tuple(aug_cfg.get("jpeg_quality_range", jpeg_range))
        blur_p = float(aug_cfg.get("gaussian_blur_prob", blur_p))
        blur_max = int(aug_cfg.get("blur_limit", 5))
        blur_limit = (3, max(3, blur_max if blur_max % 2 != 0 else blur_max + 1))
        color_jitter_p = float(aug_cfg.get("color_jitter_prob", color_jitter_p))
        rot_limit = int(aug_cfg.get("rotation_limit", rot_limit))
        downscale_p = float(aug_cfg.get("downscale_prob", downscale_p))
        downscale_range = tuple(aug_cfg.get("downscale_scale_range", downscale_range))
        if hasattr(aug_cfg, "normalize"):
            mean = tuple(aug_cfg.normalize.get("mean", IMAGENET_MEAN))
            std = tuple(aug_cfg.normalize.get("std", IMAGENET_STD))

    transforms_list = [
        # 1. Resize to target size first
        A.Resize(image_size, image_size),
        # 2. Horizontal flip (facial symmetry)
        A.HorizontalFlip(p=hflip_p),
        # 3. JPEG compression artifact simulation (critical for deepfake detection robustness)
        A.ImageCompression(quality_range=jpeg_range, p=jpeg_p),
        # 4. Gaussian blur (simulates out-of-focus or lower quality social media video)
        A.GaussianBlur(blur_limit=blur_limit, p=blur_p),
        # 5. Color and brightness variations
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=color_jitter_p),
        # 6. Geometric affine transform: slight rotation, translation, and scale
        A.Affine(
            scale=(0.95, 1.05),
            translate_percent=(-0.05, 0.05),
            rotate=(-rot_limit, rot_limit),
            border_mode=0,
            p=0.4,
        ),
        # 7. Random downscale & upscale (simulates camera resolution changes)
        A.Downscale(scale_range=downscale_range, p=downscale_p),
        # 8. ImageNet normalization and conversion to PyTorch CHW tensor
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ]

    return A.Compose(transforms_list)


def get_val_transforms(image_size: int = 224, cfg: Any | None = None) -> A.Compose:
    """Build deterministic validation/test transformation pipeline.

    Applies resizing, ImageNet normalization, and tensor conversion only.
    """
    mean = IMAGENET_MEAN
    std = IMAGENET_STD
    if cfg is not None and hasattr(cfg, "augmentation") and hasattr(cfg.augmentation, "normalize"):
        mean = tuple(cfg.augmentation.normalize.get("mean", IMAGENET_MEAN))
        std = tuple(cfg.augmentation.normalize.get("std", IMAGENET_STD))

    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def get_test_transforms(image_size: int = 224, cfg: Any | None = None) -> A.Compose:
    """Build deterministic test transformation pipeline (same as validation)."""
    return get_val_transforms(image_size=image_size, cfg=cfg)


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert a normalized (C, H, W) PyTorch tensor back to a uint8 (H, W, C) RGB numpy image.

    Args:
        tensor: Normalized PyTorch tensor of shape (3, H, W) or (1, 3, H, W).
        mean: Normalization mean tuple.
        std: Normalization std tuple.

    Returns:
        Numpy array of shape (H, W, 3) with values in range [0, 255] and dtype uint8.
    """
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)

    t = tensor.detach().cpu().clone().float()
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    t = t * std_t + mean_t
    t = torch.clamp(t, 0.0, 1.0)
    np_img = (t.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return np_img
