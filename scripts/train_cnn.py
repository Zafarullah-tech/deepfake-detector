"""CLI script to train single-frame spatial CNN deepfake detectors.

Supports EfficientNet-B0 and Xception with two-stage fine-tuning,
mixed precision, class-weighted loss, and early stopping on validation AUC.

Usage:
    python scripts/train_cnn.py --model efficientnet_b0 --config configs/default.yaml
    python scripts/train_cnn.py --model xception --epochs 15 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataloaders import build_frame_dataloaders
from src.models.cnn import build_cnn_model, get_model_flops_and_params
from src.training.trainer import Trainer
from src.utils.config import load_config
from src.utils.device import describe_device, get_device
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger("deepfake_detector.train_cnn")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for CNN training."""
    parser = argparse.ArgumentParser(description="Train CNN spatial deepfake detector.")
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet_b0",
        choices=["efficientnet_b0", "efficientnet", "xception", "legacy_xception"],
        help="Model architecture: 'efficientnet_b0' or 'xception'",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override total training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override initial learning rate",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint .pt file to resume from",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Custom experiment run name",
    )
    parser.add_argument(
        "--two-stage",
        action="store_true",
        default=None,
        help="Enable two-stage fine-tuning (train head first)",
    )
    return parser.parse_args()


def print_model_summary(
    model: torch.nn.Module,
    model_name: str,
    image_size: int,
    device: torch.device,
) -> None:
    """Print clean summary of model parameters and FLOPs."""
    total_params, trainable_params, flops = get_model_flops_and_params(
        model, input_size=(1, 3, image_size, image_size), device=device
    )

    print("\n" + "=" * 65)
    print(f"MODEL ARCHITECTURE SUMMARY: {model_name.upper()}")
    print("=" * 65)
    print(f"Input Resolution:       {image_size} x {image_size} x 3")
    print(f"Total Parameters:       {total_params:,} ({total_params / 1e6:.2f} M)")
    print(f"Trainable Parameters:   {trainable_params:,} ({trainable_params / 1e6:.2f} M)")
    print(f"Non-trainable Params:   {total_params - trainable_params:,}")
    if flops is not None:
        print(f"Approximate FLOPs/MACs: {flops:,} ({flops / 1e9:.2f} GFLOPs)")
    else:
        print("Approximate FLOPs:      (Install 'thop' for exact FLOP profiling)")
    print("=" * 65 + "\n")


def main() -> None:
    """Execute end-to-end CNN training and save summary artifacts."""
    args = parse_args()
    cfg = load_config(args.config)

    # Apply CLI overrides to config
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.lr is not None:
        cfg.training.learning_rate = args.lr
    if args.two_stage is not None:
        cfg.training.two_stage.enabled = args.two_stage

    # Automatically set image size based on model if not overridden
    # Xception operates natively on 299x299, EfficientNet-B0 on 224x224
    if "xception" in args.model.lower():
        cfg.model.image_size = 299
    else:
        cfg.model.image_size = 224
    cfg.model.name = args.model

    # Set random seeds for reproducibility
    seed = int(cfg.project.get("seed", 42))
    deterministic = bool(cfg.project.get("deterministic", True))
    set_seed(seed=seed, deterministic=deterministic)

    device = get_device("auto")
    logger.info("Using compute device: %s", describe_device(device))

    # Experiment name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = args.name or f"{args.model}_{timestamp}"

    # 1. Build DataLoaders
    logger.info("Building DataLoaders for train and validation splits...")
    dataloaders, pos_weight = build_frame_dataloaders(cfg, splits=("train", "val"))

    if "train" not in dataloaders or len(dataloaders["train"]) == 0:
        logger.error(
            "Training DataLoader is empty! Please verify data/processed/metadata.csv "
            "or run: python scripts/preprocess.py"
        )
        sys.exit(1)

    # 2. Build Model
    dropout = float(cfg.model.get("dropout", 0.3))
    pretrained = bool(cfg.model.get("pretrained", True))
    model = build_cnn_model(
        model_name=args.model,
        pretrained=pretrained,
        dropout=dropout,
        num_classes=1,
    )

    # Print FLOPs and Parameter Counts
    print_model_summary(model, args.model, cfg.model.image_size, device)

    # Clear any thop profiling hooks that were attached during FLOPs calculation
    def _clear_thop_hooks(m: torch.nn.Module) -> None:
        """Recursively remove thop forward/backward hooks before training begins."""
        if hasattr(m, "_forward_hooks"):
            m._forward_hooks.clear()
        if hasattr(m, "_forward_pre_hooks"):
            m._forward_pre_hooks.clear()
        if hasattr(m, "_backward_hooks"):
            m._backward_hooks.clear()
        for child in m.children():
            _clear_thop_hooks(child)

    _clear_thop_hooks(model)

    # 3. Instantiate Trainer
    trainer = Trainer(
        model=model,
        cfg=cfg,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        pos_weight=pos_weight,
        device=device,
        experiment_name=exp_name,
    )

    # 4. Train Model
    results = trainer.fit(resume_checkpoint=args.resume)

    # 5. Save summary report
    report_path = Path(cfg.paths.reports) / f"{exp_name}_training_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_data = {
        "model_name": args.model,
        "experiment_name": exp_name,
        "image_size": cfg.model.image_size,
        "total_epochs": cfg.training.epochs,
        "batch_size": cfg.training.batch_size,
        "learning_rate": cfg.training.learning_rate,
        "pos_weight": pos_weight,
        "best_epoch": results["best_epoch"],
        "best_val_auc": results["best_metric"],
        "device": describe_device(device),
        "timestamp": timestamp,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    logger.info("Training complete! Run summary saved to: %s", report_path)


if __name__ == "__main__":
    main()
