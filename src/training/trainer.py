"""Production-grade Trainer class for Deepfake Detection.

Features:
- BCEWithLogitsLoss and Binary Focal Loss with positive class weighting.
- AdamW optimizer with CosineAnnealingLR and OneCycleLR schedulers.
- Mixed precision training (torch.cuda.amp) and gradient clipping.
- Early stopping on validation ROC-AUC and best-checkpoint saving.
- Two-stage fine-tuning (train head first, unfreeze backbone with reduced LR).
- Multi-channel logging: Console, CSV metrics log, and TensorBoard.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.device import autocast_enabled, describe_device, get_device

# Optional TensorBoard support
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover
    SummaryWriter = None

logger = logging.getLogger("deepfake_detector.training.trainer")


class BinaryFocalLossWithLogits(nn.Module):
    """Numerically stable Binary Focal Loss for class-imbalanced deepfake classification."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean") -> None:
        """Initialize focal loss weighting parameters and base BCE loss."""
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal-modulated binary cross-entropy loss from raw logits."""
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * torch.pow(1.0 - p_t, self.gamma)
        loss = focal_weight * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class Trainer:
    """Trainer for training, validating, and checkpointing deepfake detection models."""

    def __init__(
        self,
        model: nn.Module,
        cfg: Any,
        train_loader: DataLoader,
        val_loader: DataLoader,
        pos_weight: float = 1.0,
        device: torch.device | None = None,
        checkpoint_dir: str | Path | None = None,
        log_dir: str | Path | None = None,
        experiment_name: str = "run",
    ) -> None:
        """Configure optimizer, loss criterion, AMP scaler, and output directories."""
        self.cfg = cfg
        self.device = device or get_device("auto")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.pos_weight = pos_weight

        # Checkpointing and logging paths
        self.checkpoint_dir = Path(checkpoint_dir or cfg.paths.checkpoints)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir or cfg.paths.logs) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name

        # Mixed precision (compatible with both PyTorch 2.x torch.amp and legacy torch.cuda.amp)
        self.use_amp = autocast_enabled(
            self.device, requested=bool(cfg.training.get("mixed_precision", True))
        )
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.gradient_clip_norm = float(cfg.training.get("gradient_clip_norm", 1.0))

        # Loss function
        loss_type = str(cfg.training.get("loss", "bce")).lower()
        if loss_type == "focal":
            self.criterion: nn.Module = BinaryFocalLossWithLogits(alpha=0.25, gamma=2.0)
            logger.info("Using BinaryFocalLossWithLogits")
        else:
            pos_weight_tensor = torch.tensor([self.pos_weight], device=self.device)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
            logger.info("Using BCEWithLogitsLoss with pos_weight=%.3f", self.pos_weight)

        # Early stopping and best tracking
        es_cfg = cfg.training.get("early_stopping", {})
        self.patience = int(es_cfg.get("patience", 5))
        self.target_metric = str(es_cfg.get("metric", "val_auc"))
        self.metric_mode = str(es_cfg.get("mode", "max"))
        self.best_score = -float("inf") if self.metric_mode == "max" else float("inf")
        self.best_epoch = 0
        self.patience_counter = 0

        # TensorBoard & CSV Loggers
        self.tb_writer = (
            SummaryWriter(log_dir=str(self.log_dir)) if SummaryWriter is not None else None
        )
        self.csv_log_path = self.log_dir / "metrics.csv"
        self._init_csv_log()

        # Training hyperparams
        self.total_epochs = int(cfg.training.get("epochs", 20))
        self.learning_rate = float(cfg.training.get("learning_rate", 1e-4))
        self.weight_decay = float(cfg.training.get("weight_decay", 1e-4))

        # Two-stage fine-tuning setup
        two_stage_cfg = cfg.training.get("two_stage", {})
        self.two_stage_enabled = bool(two_stage_cfg.get("enabled", True))
        self.stage1_epochs = int(two_stage_cfg.get("stage1_epochs", 3))
        self.stage2_lr = float(two_stage_cfg.get("stage2_lr", 1e-5))

        logger.info(
            "Trainer initialized on %s | AMP: %s | Epochs: %d | LR: %.2e",
            describe_device(self.device),
            self.use_amp,
            self.total_epochs,
            self.learning_rate,
        )

    def _init_csv_log(self) -> None:
        """Create CSV log file with header if not exists."""
        if not self.csv_log_path.exists():
            with open(self.csv_log_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "epoch",
                        "train_loss",
                        "val_loss",
                        "val_auc",
                        "val_acc",
                        "val_precision",
                        "val_recall",
                        "val_f1",
                        "lr",
                    ]
                )

    def _build_optimizer_and_scheduler(
        self, lr: float, epochs: int
    ) -> tuple[torch.optim.Optimizer, Any]:
        """Configure optimizer and learning rate scheduler."""
        # Only optimize parameters that require gradients
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt_type = str(self.cfg.training.get("optimizer", "adamw")).lower()

        if opt_type == "sgd":
            optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=self.weight_decay)
        elif opt_type == "adam":
            optimizer = torch.optim.Adam(params, lr=lr, weight_decay=self.weight_decay)
        else:
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=self.weight_decay)

        sched_type = str(self.cfg.training.get("scheduler", "cosine")).lower()
        if sched_type == "onecycle":
            total_steps = epochs * len(self.train_loader)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=lr, total_steps=max(1, total_steps)
            )
        elif sched_type == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs), eta_min=1e-6
            )

        return optimizer, scheduler

    def _autocast_context(self):
        """Context manager for mixed precision autocasting."""
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            dev_type = "cuda" if self.device.type == "cuda" else "cpu"
            return torch.amp.autocast(dev_type, enabled=self.use_amp)
        return torch.cuda.amp.autocast(enabled=self.use_amp)

    def train_one_epoch(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        is_step_scheduler: bool = False,
    ) -> float:
        """Train model for a single epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch:02d}/{self.total_epochs:02d} [Train]",
            leave=False,
        )
        for _batch_idx, batch in enumerate(pbar):
            # Batch is either (images, labels) or (clips, labels, video_ids)
            images = batch[0].to(self.device, non_blocking=True)
            labels = batch[1].to(self.device, non_blocking=True)

            optimizer.zero_grad()

            with self._autocast_context():
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            self.scaler.scale(loss).backward()

            if self.gradient_clip_norm > 0:
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)

            self.scaler.step(optimizer)
            self.scaler.update()

            if is_step_scheduler:
                scheduler.step()

            batch_loss = loss.item()
            total_loss += batch_loss
            pbar.set_postfix({"loss": f"{batch_loss:.4f}"})

        return total_loss / max(1, num_batches)

    @torch.no_grad()
    def evaluate(self, epoch: int) -> dict[str, float]:
        """Evaluate model on the validation split."""
        self.model.eval()
        total_loss = 0.0
        all_targets: list[int] = []
        all_probs: list[float] = []

        pbar = tqdm(
            self.val_loader, desc=f"Epoch {epoch:02d}/{self.total_epochs:02d} [Val]", leave=False
        )
        for batch in pbar:
            images = batch[0].to(self.device, non_blocking=True)
            labels = batch[1].to(self.device, non_blocking=True)

            with self._autocast_context():
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            total_loss += loss.item()
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            targets = labels.cpu().numpy().flatten().astype(int)

            all_probs.extend(probs.tolist())
            all_targets.extend(targets.tolist())

        val_loss = total_loss / max(1, len(self.val_loader))
        y_true = np.array(all_targets)
        y_prob = np.array(all_probs)
        y_pred = (y_prob >= 0.5).astype(int)

        # Compute ROC-AUC (safe if only 1 class present in tiny batches)
        try:
            val_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
        except Exception:
            val_auc = 0.5

        val_acc = float(accuracy_score(y_true, y_pred))
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )

        return {
            "val_loss": val_loss,
            "val_auc": val_auc,
            "val_acc": val_acc,
            "val_precision": float(precision),
            "val_recall": float(recall),
            "val_f1": float(f1),
        }

    def fit(self, resume_checkpoint: str | Path | None = None) -> dict[str, Any]:
        """Execute full training loop with two-stage fine-tuning and early stopping."""
        start_epoch = 1

        # Check for checkpoint resume
        if resume_checkpoint:
            ckpt = load_checkpoint(resume_checkpoint, model=self.model, map_location=self.device)
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            self.best_score = float(
                ckpt.get("metrics", {}).get(self.target_metric, self.best_score)
            )
            logger.info(
                "Resumed from checkpoint: %s (starting epoch %d)", resume_checkpoint, start_epoch
            )

        logger.info("=" * 65)
        logger.info("STARTING TRAINING PIPELINE: %s", self.experiment_name)
        logger.info("=" * 65)

        # Stage 1: Head Only
        if (
            self.two_stage_enabled
            and hasattr(self.model, "freeze_backbone")
            and start_epoch <= self.stage1_epochs
        ):
            logger.info(
                "\n>>> STAGE 1: Training classifier head with frozen backbone for %d epochs...",
                self.stage1_epochs,
            )
            self.model.freeze_backbone()
            optimizer, scheduler = self._build_optimizer_and_scheduler(
                lr=self.learning_rate, epochs=self.stage1_epochs
            )

            for epoch in range(start_epoch, self.stage1_epochs + 1):
                train_loss = self.train_one_epoch(epoch, optimizer, scheduler)
                metrics = self.evaluate(epoch)
                metrics["train_loss"] = train_loss
                current_lr = optimizer.param_groups[0]["lr"]
                metrics["lr"] = current_lr
                scheduler.step()

                self._log_epoch(epoch, metrics)
                self._check_best_and_early_stop(epoch, metrics, optimizer, scheduler)

            start_epoch = self.stage1_epochs + 1

        # Stage 2: Unfreeze Backbone & Fine-tune Entire Model
        if hasattr(self.model, "unfreeze_backbone"):
            logger.info(
                "\n>>> STAGE 2: Unfreezing backbone for full fine-tuning (LR=%.2e)...",
                self.stage2_lr,
            )
            self.model.unfreeze_backbone()

        remaining_epochs = max(1, self.total_epochs - start_epoch + 1)
        optimizer, scheduler = self._build_optimizer_and_scheduler(
            lr=self.stage2_lr if self.two_stage_enabled else self.learning_rate,
            epochs=remaining_epochs,
        )

        for epoch in range(start_epoch, self.total_epochs + 1):
            train_loss = self.train_one_epoch(epoch, optimizer, scheduler)
            metrics = self.evaluate(epoch)
            metrics["train_loss"] = train_loss
            current_lr = optimizer.param_groups[0]["lr"]
            metrics["lr"] = current_lr
            scheduler.step()

            self._log_epoch(epoch, metrics)
            should_stop = self._check_best_and_early_stop(epoch, metrics, optimizer, scheduler)
            if should_stop:
                logger.info(
                    "Early stopping triggered at epoch %d. Best %s: %.4f",
                    epoch,
                    self.target_metric,
                    self.best_score,
                )
                break

        if self.tb_writer:
            self.tb_writer.close()

        logger.info("=" * 65)
        logger.info(
            "Training Finished! Best %s: %.4f (Epoch %d)",
            self.target_metric,
            self.best_score,
            self.best_epoch,
        )
        logger.info("Checkpoints saved in: %s", self.checkpoint_dir)
        logger.info("=" * 65)

        return {"best_epoch": self.best_epoch, "best_metric": self.best_score}

    def _log_epoch(self, epoch: int, metrics: dict[str, float]) -> None:
        """Log epoch metrics to console, CSV, and TensorBoard."""
        logger.info(
            "Epoch %02d/%02d | Train Loss: %.4f | Val Loss: %.4f | Val AUC: %.4f | Val Acc: %.4f | F1: %.4f | LR: %.2e",
            epoch,
            self.total_epochs,
            metrics["train_loss"],
            metrics["val_loss"],
            metrics["val_auc"],
            metrics["val_acc"],
            metrics["val_f1"],
            metrics["lr"],
        )

        # Write to CSV
        with open(self.csv_log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    round(metrics["train_loss"], 5),
                    round(metrics["val_loss"], 5),
                    round(metrics["val_auc"], 5),
                    round(metrics["val_acc"], 5),
                    round(metrics["val_precision"], 5),
                    round(metrics["val_recall"], 5),
                    round(metrics["val_f1"], 5),
                    f"{metrics['lr']:.2e}",
                ]
            )

        # Write to TensorBoard
        if self.tb_writer:
            for k, v in metrics.items():
                self.tb_writer.add_scalar(k, v, epoch)

    def _check_best_and_early_stop(
        self, epoch: int, metrics: dict[str, float], optimizer: Any, scheduler: Any
    ) -> bool:
        """Track best score, save checkpoints, and evaluate early stopping."""
        score = metrics.get(self.target_metric, 0.0)
        improved = (
            (score > self.best_score) if self.metric_mode == "max" else (score < self.best_score)
        )

        # Always save last checkpoint
        last_ckpt_path = self.checkpoint_dir / f"{self.experiment_name}_last.pt"
        save_checkpoint(
            last_ckpt_path,
            model=self.model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            metrics=metrics,
            config=self.cfg.to_dict() if hasattr(self.cfg, "to_dict") else dict(self.cfg),
        )

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.patience_counter = 0

            best_ckpt_path = self.checkpoint_dir / f"{self.experiment_name}_best.pt"
            save_checkpoint(
                best_ckpt_path,
                model=self.model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=metrics,
                config=self.cfg.to_dict() if hasattr(self.cfg, "to_dict") else dict(self.cfg),
            )
            logger.info(
                "Saved new best checkpoint: %s (Val AUC: %.4f)",
                best_ckpt_path.name,
                self.best_score,
            )
        else:
            self.patience_counter += 1

        return self.patience_counter >= self.patience
