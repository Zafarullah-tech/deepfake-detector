"""Evaluation CLI script for trained Deepfake Detection models.

Loads a checkpoint, evaluates performance on the test split, computes
optimal decision threshold via Youden's J, per-method accuracy breakdown,
and saves metrics JSON and publication-quality figures (ROC, Confusion Matrix).

Usage:
    python scripts/evaluate.py --checkpoint outputs/checkpoints/efficientnet_b0_best.pt
    python scripts/evaluate.py --model xception --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataloaders import build_frame_dataloaders
from src.evaluation.metrics import (
    compute_binary_metrics,
    compute_per_method_metrics,
    find_optimal_threshold_youden,
    plot_confusion_matrix,
    plot_per_method_accuracy,
    plot_roc_curve,
)
from src.models.cnn import build_cnn_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.device import describe_device, get_device
from src.utils.logger import get_logger

logger = get_logger("deepfake_detector.evaluate")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate deepfake detection model on test split.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained model checkpoint (.pt)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet_b0",
        choices=["efficientnet_b0", "efficientnet", "xception", "legacy_xception"],
        help="Model architecture name",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val", "train"],
        help="Split to evaluate on",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size for evaluation",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Default decision threshold",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: 'auto', 'cuda', or 'cpu'",
    )
    return parser.parse_args()


@torch.no_grad()
def run_evaluation_loop(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run forward passes and return ground truth labels and predicted probabilities."""
    model.eval()
    all_targets: list[float] = []
    all_probs: list[float] = []

    for batch in tqdm(data_loader, desc="Evaluating", leave=False):
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True)

        logits = model(images)
        probs = torch.sigmoid(logits)

        all_probs.extend(probs.cpu().numpy().flatten().tolist())
        all_targets.extend(labels.cpu().numpy().flatten().tolist())

    return np.array(all_targets, dtype=int), np.array(all_probs, dtype=float)


def print_evaluation_summary(
    model_name: str,
    metrics_50: dict[str, Any],
    optimal_th: float,
    metrics_opt: dict[str, Any],
    method_df: pd.DataFrame,
) -> None:
    """Print clean formatted terminal summary."""
    print("\n" + "=" * 65)
    print(f"TEST EVALUATION REPORT: {model_name.upper()}")
    print("=" * 65)
    print(f"ROC-AUC Score:          {metrics_50['roc_auc']:.4f}")
    print(f"Optimal Threshold (J):  {optimal_th:.4f} (Youden's J index)")
    print("-" * 65)
    print(
        f"Metrics at τ = 0.50:    Accuracy: {metrics_50['accuracy']*100:.2f}% | Precision: {metrics_50['precision']:.4f} | Recall: {metrics_50['recall']:.4f} | F1: {metrics_50['f1']:.4f}"
    )
    print(
        f"Metrics at τ = {optimal_th:.2f}:    Accuracy: {metrics_opt['accuracy']*100:.2f}% | Precision: {metrics_opt['precision']:.4f} | Recall: {metrics_opt['recall']:.4f} | F1: {metrics_opt['f1']:.4f}"
    )
    print("-" * 65)
    print("Confusion Matrix (τ = 0.50):")
    cm = metrics_50["confusion_matrix"]
    print(f"  True Authentic (TN):  {cm['tn']:,}    False Authentic (FN): {cm['fn']:,}")
    print(f"  False Manip (FP):     {cm['fp']:,}    True Manip (TP):      {cm['tp']:,}")
    print("-" * 65)
    print("Per-Method Breakdown:")
    for _, r in method_df.iterrows():
        lbl_str = "REAL" if r["expected_label"] == 0 else "FAKE"
        print(
            f"  - {r['method']:<18} ({lbl_str:<4}):  Accuracy = {r['accuracy']*100:.1f}%  (N = {r['samples']:,})"
        )
    print("=" * 65 + "\n")


def main() -> None:
    """Run model evaluation on the target split and export metrics & plots."""
    args = parse_args()
    cfg = load_config(args.config)

    device = get_device(args.device)
    logger.info("Evaluating on device: %s", describe_device(device))

    # Determine model architecture name
    model_name = args.model
    if args.checkpoint and "xception" in Path(args.checkpoint).name.lower():
        model_name = "xception"
    elif args.checkpoint and "efficientnet" in Path(args.checkpoint).name.lower():
        model_name = "efficientnet_b0"

    # Match image resolution
    image_size = 299 if "xception" in model_name else 224
    cfg.model.image_size = image_size
    if args.batch_size:
        cfg.training.batch_size = args.batch_size

    # 1. Build test DataLoader
    dataloaders, _ = build_frame_dataloaders(cfg, splits=(args.split,), use_sampler=False)
    if args.split not in dataloaders or len(dataloaders[args.split]) == 0:
        logger.error("No samples found in '%s' split. Please verify metadata.csv.", args.split)
        sys.exit(1)
    test_loader = dataloaders[args.split]

    # 2. Build and load Model
    model = build_cnn_model(model_name=model_name, pretrained=False, num_classes=1)

    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else Path(cfg.paths.checkpoints) / f"{model_name}_best.pt"
    )
    if ckpt_path.exists():
        logger.info("Loading checkpoint from: %s", ckpt_path)
        load_checkpoint(ckpt_path, model=model, map_location=device)
    else:
        logger.warning(
            "Checkpoint '%s' not found. Using initialized weights for dry-run/evaluation.",
            ckpt_path,
        )

    model = model.to(device)

    # 3. Run Inference Loop
    y_true, y_prob = run_evaluation_loop(model, test_loader, device)

    # 4. Compute Metrics & Optimal Threshold
    optimal_th, best_j = find_optimal_threshold_youden(y_true, y_prob)
    metrics_50 = compute_binary_metrics(y_true, y_prob, threshold=0.50)
    metrics_opt = compute_binary_metrics(y_true, y_prob, threshold=optimal_th)

    # 5. Method breakdown from test split DataFrame
    test_df = test_loader.dataset.df.copy()
    test_df["probability"] = y_prob
    method_df = compute_per_method_metrics(test_df, threshold=0.50)

    # 6. Save Publication-Quality Figures
    figures_dir = Path(cfg.paths.figures)
    reports_dir = Path(cfg.paths.reports)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    roc_path = figures_dir / f"{model_name}_roc_curve.png"
    cm_path = figures_dir / f"{model_name}_confusion_matrix.png"
    method_path = figures_dir / f"{model_name}_method_accuracy.png"

    plot_roc_curve(
        y_true, y_prob, output_path=roc_path, model_name=model_name, optimal_threshold=optimal_th
    )
    plot_confusion_matrix(
        metrics_50["confusion_matrix"], output_path=cm_path, model_name=model_name
    )
    plot_per_method_accuracy(method_df, output_path=method_path, model_name=model_name)

    # 7. Save Metrics JSON and Predictions CSV
    eval_payload = {
        "model_name": model_name,
        "split": args.split,
        "sample_count": len(y_true),
        "optimal_threshold_youden": round(optimal_th, 4),
        "metrics_default_threshold_0_5": metrics_50,
        "metrics_optimal_threshold": metrics_opt,
        "per_method_accuracy": method_df.to_dict(orient="records"),
    }
    json_path = reports_dir / f"{model_name}_{args.split}_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    pred_csv_path = reports_dir / f"{model_name}_{args.split}_predictions.csv"
    test_df.to_csv(pred_csv_path, index=False)

    print_evaluation_summary(model_name, metrics_50, optimal_th, metrics_opt, method_df)
    logger.info("Saved evaluation JSON report to: %s", json_path)


if __name__ == "__main__":
    main()
