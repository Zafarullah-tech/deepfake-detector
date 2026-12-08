"""Saves an augmented training batch as a publication-ready image grid for the report.

Usage:
    python scripts/save_augmented_batch.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataloaders import build_frame_dataloaders
from src.data.transforms import denormalize_tensor
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("deepfake_detector.save_augmented_batch")


def save_augmented_grid(
    images: torch.Tensor,
    labels: torch.Tensor,
    output_path: Path,
    n_rows: int = 4,
    n_cols: int = 4,
) -> None:
    """Save grid of augmented images with color-coded labels."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_samples = min(len(images), n_rows * n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.2, n_rows * 3.4), dpi=300)
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for i in range(len(axes_flat)):
        ax = axes_flat[i]
        if i < total_samples:
            img_tensor = images[i]
            lbl = int(labels[i].item())
            img_rgb = denormalize_tensor(img_tensor)

            ax.imshow(img_rgb)
            is_fake = lbl == 1
            title = "MANIPULATED / FAKE (1)" if is_fake else "AUTHENTIC / REAL (0)"
            color = "#c0392b" if is_fake else "#27ae60"

            # Color-coded frame around image
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(3.0)

            ax.set_title(title, color=color, fontsize=10, weight="bold", pad=6)
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(
        "Albumentations Deepfake Data Augmentation Batch Sample\n(JPEG Compression, Blur, Affine, Jitter, Downscale)",
        fontsize=13,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved augmented batch grid to: %s", output_path)


def main() -> None:
    """Load one augmented training batch and render it to an image grid."""
    parser = argparse.ArgumentParser(description="Save augmented training batch as image grid.")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml", help="Path to config file"
    )
    parser.add_argument("--output", type=str, default="outputs/figures/augmented_batch_grid.png")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    cfg = load_config(args.config)
    csv_path = Path(cfg.paths.metadata_csv)

    if not csv_path.exists():
        logger.error(
            "Metadata CSV not found at %s. Please run scripts/preprocess.py first.", csv_path
        )
        sys.exit(1)

    logger.info("Building train DataLoader to fetch augmented batch...")
    # Override batch size for visualization
    cfg.training.batch_size = args.batch_size
    dataloaders, pos_weight = build_frame_dataloaders(cfg, splits=("train",))

    if "train" not in dataloaders or len(dataloaders["train"]) == 0:
        logger.error("No training data found in %s", csv_path)
        sys.exit(1)

    train_loader = dataloaders["train"]
    images, labels = next(iter(train_loader))

    logger.info("Fetched batch of %d images with shape: %s", len(images), images.shape)
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    save_augmented_grid(images, labels, output_path=output_path, n_rows=4, n_cols=4)
    print(f"\n[SUCCESS] Augmented batch image grid saved to: {output_path}\n")


if __name__ == "__main__":
    main()
