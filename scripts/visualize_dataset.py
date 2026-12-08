"""Dataset exploration and visualization script for Deepfake Detection.

Generates publication-quality visualizations:
1. Real vs. Fake face crops comparison grid (outputs/figures/real_vs_fake_grid.png)
2. Class balance and manipulation method distribution bar chart (outputs/figures/dataset_balance.png)

Usage:
    python scripts/visualize_dataset.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("deepfake_detector.visualize_dataset")

# Publication-ready aesthetic settings
plt.style.use(
    "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
)
plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "sans-serif",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.dpi": 300,
    }
)


def plot_class_balance(df: pd.DataFrame, output_path: Path) -> None:
    """Plot dataset balance across splits and manipulation methods."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Subplot 1: Distribution by Split and Label
    split_label_counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    split_label_counts.columns = ["Real (0)", "Fake (1)"]
    split_label_counts.plot(
        kind="bar",
        stacked=False,
        ax=axes[0],
        color=["#2ecc71", "#e74c3c"],
        edgecolor="black",
        linewidth=0.8,
    )
    axes[0].set_title("Crops Distribution Across Splits", weight="bold")
    axes[0].set_xlabel("Split")
    axes[0].set_ylabel("Number of Face Crops")
    axes[0].grid(axis="y", linestyle="--", alpha=0.7)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%d", padding=3, fontsize=9)

    # Subplot 2: Breakdown by Manipulation Method
    method_counts = df["method"].value_counts()
    colors = plt.cm.Set2(np.linspace(0, 1, len(method_counts)))
    axes[1].barh(
        method_counts.index, method_counts.values, color=colors, edgecolor="black", linewidth=0.8
    )
    axes[1].set_title("Distribution by Manipulation Method / Source", weight="bold")
    axes[1].set_xlabel("Number of Crops")
    axes[1].grid(axis="x", linestyle="--", alpha=0.7)
    for i, v in enumerate(method_counts.values):
        axes[1].text(v + max(1, int(v * 0.02)), i, str(v), va="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved class balance figure to: %s", output_path)


def plot_real_vs_fake_grid(df: pd.DataFrame, output_path: Path, n_samples: int = 4) -> None:
    """Plot a side-by-side grid of Real vs Fake face crops."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    reals = df[df["label"] == 0]
    fakes = df[df["label"] == 1]

    n_show = min(n_samples, len(reals), len(fakes))
    if n_show == 0:
        logger.warning("Not enough samples to render real vs fake image grid.")
        return

    sampled_reals = reals.sample(n=n_show, random_state=42).reset_index(drop=True)
    sampled_fakes = fakes.sample(n=n_show, random_state=42).reset_index(drop=True)

    fig, axes = plt.subplots(2, n_show, figsize=(3.2 * n_show, 6.5))
    if n_show == 1:
        axes = np.expand_dims(axes, axis=1)

    # Row 0: Real crops
    for col_idx in range(n_show):
        row_data = sampled_reals.iloc[col_idx]
        img_path = Path(row_data["frame_path"])
        ax = axes[0, col_idx]
        try:
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
        except Exception:
            # Placeholder if image file not on disk
            ax.text(0.5, 0.5, f"Real Face\n{row_data['video_id'][:12]}", ha="center", va="center")
            ax.set_facecolor("#e8f8f5")

        ax.set_title(
            f"REAL: {row_data['method']}\nVid: {str(row_data['video_id'])[:10]}",
            color="#27ae60",
            fontsize=10,
        )
        ax.axis("off")

    # Row 1: Fake crops
    for col_idx in range(n_show):
        row_data = sampled_fakes.iloc[col_idx]
        img_path = Path(row_data["frame_path"])
        ax = axes[1, col_idx]
        try:
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
        except Exception:
            # Placeholder if image file not on disk
            ax.text(0.5, 0.5, f"Fake Face\n{row_data['video_id'][:12]}", ha="center", va="center")
            ax.set_facecolor("#fdedec")

        ax.set_title(
            f"FAKE: {row_data['method']}\nVid: {str(row_data['video_id'])[:10]}",
            color="#c0392b",
            fontsize=10,
        )
        ax.axis("off")

    plt.suptitle(
        "Deepfake Detection: Real vs. Manipulated Face Crops Comparison",
        fontsize=14,
        weight="bold",
        y=0.98,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved face crops grid figure to: %s", output_path)


def main() -> None:
    """Summarize metadata splits and generate dataset diagnostic plots."""
    parser = argparse.ArgumentParser(description="Visualize dataset balance and face crops.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--metadata", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    csv_path = Path(args.metadata) if args.metadata else Path(cfg.paths.metadata_csv)

    if not csv_path.exists():
        logger.warning(
            "Metadata CSV not found at %s. Please run scripts/preprocess.py first.", csv_path
        )
        return

    df = pd.read_csv(csv_path)
    logger.info("Loaded metadata CSV with %d rows.", len(df))

    # Print summary statistics to terminal
    print("\n" + "=" * 60)
    print("DATASET SUMMARY STATISTICS")
    print("=" * 60)
    print(f"Total Crops:      {len(df)}")
    print(f"Unique Videos:    {df['video_id'].nunique()}")
    print("\n[Split Breakdown]")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print("\n[Method Breakdown]")
    print(df["method"].value_counts())
    print("=" * 60 + "\n")

    fig_dir = Path(cfg.paths.figures)
    plot_class_balance(df, fig_dir / "dataset_balance.png")
    plot_real_vs_fake_grid(df, fig_dir / "real_vs_fake_grid.png")


if __name__ == "__main__":
    main()
