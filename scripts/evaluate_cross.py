"""Cross‑dataset evaluation script.

Loads a trained spatial (or temporal) model checkpoint and evaluates it on
external test sets (Celeb‑DF and DFDC) defined in a YAML configuration file.
Metrics (AUC, accuracy, precision, recall, F1) are saved per‑dataset as JSON
and a summary CSV/Markdown is produced.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Project imports – ensure root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataloaders import build_frame_dataloaders
from src.evaluation.metrics import (
    compute_binary_metrics,
    compute_per_method_metrics,
    find_optimal_threshold_youden,
    plot_confusion_matrix,
    plot_roc_curve,
)
from src.models.cnn import build_cnn_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.device import describe_device, get_device
from src.utils.logger import get_logger

logger = get_logger("deepfake_detector.evaluate_cross")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for cross-dataset evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint on multiple external test datasets."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the trained model checkpoint (.pt).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet_b0",
        choices=["efficientnet_b0", "efficientnet", "xception", "legacy_xception"],
        help="Model architecture name.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cross_dataset.yaml",
        help="Path to YAML config containing external dataset definitions.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size for evaluation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: 'auto', 'cuda', or 'cpu'.",
    )
    return parser.parse_args()


@torch.no_grad()
def run_evaluation_loop(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run forward passes and return ground‑truth labels and predicted probabilities."""
    model.eval()
    all_targets: list[float] = []
    all_probs: list[float] = []
    for batch in tqdm(loader, desc="Evaluating", leave=False):
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)
        logits = model(images)
        probs = torch.sigmoid(logits)
        all_probs.extend(probs.cpu().numpy().flatten().tolist())
        all_targets.extend(labels.cpu().numpy().flatten().tolist())
    return np.array(all_targets, dtype=int), np.array(all_probs, dtype=float)


def evaluate_one_dataset(
    model: torch.nn.Module,
    cfg: Any,
    split_name: str,
    batch_size: int | None,
    device: torch.device,
) -> tuple[dict[str, Any], pd.DataFrame, np.ndarray, np.ndarray]:
    """Build a DataLoader for *split_name* and return metrics & per‑method DataFrame.

    The function re‑uses the existing ``build_frame_dataloaders`` helper which reads
    the ``metadata.csv`` for the dataset defined in ``cfg.datasets.<key>``.
    """
    # Build dataloaders for the requested split only
    dataloaders, _ = build_frame_dataloaders(cfg, splits=(split_name,), use_sampler=False)
    if split_name not in dataloaders or len(dataloaders[split_name]) == 0:
        logger.error("No samples found for split '%s'.", split_name)
        sys.exit(1)
    loader = dataloaders[split_name]
    if batch_size:
        loader.batch_size = batch_size

    y_true, y_prob = run_evaluation_loop(model, loader, device)

    # Compute baseline and optimal metrics
    optimal_th, _ = find_optimal_threshold_youden(y_true, y_prob)
    metrics_default = compute_binary_metrics(y_true, y_prob, threshold=0.50)
    metrics_opt = compute_binary_metrics(y_true, y_prob, threshold=optimal_th)

    # Per‑method breakdown (use the original DataFrame from the dataset)
    test_df = loader.dataset.df.copy()
    test_df["probability"] = y_prob
    method_df = compute_per_method_metrics(test_df, threshold=0.50)

    # Assemble a compact result dict (JSON‑serialisable)
    result = {
        "split": split_name,
        "threshold_default": 0.50,
        "threshold_optimal": optimal_th,
        "metrics_default": metrics_default,
        "metrics_optimal": metrics_opt,
    }
    return result, method_df, y_true, y_prob


def main() -> None:
    """Evaluate a checkpoint across external datasets and save summary tables."""
    args = parse_args()
    cfg = load_config(args.config)
    device = get_device(args.device)
    logger.info("Evaluating on device: %s", describe_device(device))

    # Resolve architecture from checkpoint name if needed
    model_name = args.model
    if "xception" in Path(args.checkpoint).name.lower():
        model_name = "xception"
    elif "efficientnet" in Path(args.checkpoint).name.lower():
        model_name = "efficientnet_b0"

    # Adjust image size according to architecture
    image_size = 299 if "xception" in model_name else 224
    cfg.model.image_size = image_size
    if args.batch_size:
        cfg.training.batch_size = args.batch_size

    # Build model and load weights
    model = build_cnn_model(model_name=model_name, pretrained=False, num_classes=1)
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        logger.info("Loading checkpoint from %s", ckpt_path)
        load_checkpoint(ckpt_path, model=model, map_location=device)
    else:
        logger.error("Checkpoint %s not found.", ckpt_path)
        sys.exit(1)
    model = model.to(device)

    # Datasets defined under cfg.datasets.cross (dict of key -> split name)
    if not hasattr(cfg.datasets, "cross"):
        logger.error("Configuration missing 'datasets.cross' section.")
        sys.exit(1)
    cross_cfg: dict[str, str] = cfg.datasets.cross

    all_results: list[dict[str, Any]] = []
    method_frames: dict[str, pd.DataFrame] = {}
    for key, split_name in cross_cfg.items():
        logger.info("Evaluating on cross‑dataset %s (split=%s)", key, split_name)
        res, method_df, y_true, y_prob = evaluate_one_dataset(
            model, cfg, split_name, args.batch_size, device
        )
        # Save per‑dataset JSON
        out_json = Path("outputs/reports") / f"{model_name}_cross_{key}_metrics.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2))
        logger.info("Saved metrics JSON to %s", out_json)
        # Save ROC & confusion matrix figures
        fig_dir = Path("outputs/figures")
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_roc_curve(y_true, y_prob, title=f"ROC – {key} ({model_name})")
        roc_path = fig_dir / f"{model_name}_cross_{key}_roc.png"
        plt.savefig(roc_path)
        plt.close()
        plot_confusion_matrix(y_true, (y_prob >= 0.50).astype(int), title=f"Confusion – {key}")
        cm_path = fig_dir / f"{model_name}_cross_{key}_confusion.png"
        plt.savefig(cm_path)
        plt.close()
        logger.info("Saved figures: %s, %s", roc_path, cm_path)
        all_results.append(res)
        method_frames[key] = method_df

    # Create a summary CSV/Markdown table
    summary_rows = []
    for r in all_results:
        split = r["split"]
        m_def = r["metrics_default"]
        m_opt = r["metrics_optimal"]
        summary_rows.append(
            {
                "Dataset": split,
                "AUC": m_def["roc_auc"],
                "Acc@0.5": m_def["accuracy"],
                "Acc@opt": m_opt["accuracy"],
                "F1@0.5": m_def["f1"],
                "F1@opt": m_opt["f1"],
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    csv_path = Path("outputs/reports") / f"{model_name}_cross_summary.csv"
    md_path = Path("outputs/reports") / f"{model_name}_cross_summary.md"
    summary_df.to_csv(csv_path, index=False)
    summary_df.to_markdown(md_path, index=False)
    logger.info("Saved cross‑dataset summary CSV to %s and Markdown to %s", csv_path, md_path)


if __name__ == "__main__":
    main()
