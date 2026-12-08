# Experiments & Benchmark Results

This document records training configurations, evaluation benchmarks, model comparisons, and cross-dataset generalization experiments.

## Training Configuration (`configs/default.yaml`)

- **Seed**: `42` (`deterministic: true`)
- **Loss**: Binary Cross-Entropy with Logits (`bce`), optional Focal Loss (`alpha=0.25, gamma=2.0`)
- **Class Balance**: `WeightedRandomSampler` + `pos_weight = num_real / num_fake`
- **Optimizer & Schedule**: `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), Cosine annealing with `warmup_epochs=2`
- **Two-Stage Fine-Tuning**: Stage 1 freezes backbone (`3` epochs, head LR `1e-4`); Stage 2 unfreezes full model (`stage2_lr=1e-5`)
- **Gradient Clipping**: Max norm `1.0`
- **Early Stopping**: Patience `5` epochs monitoring `val_auc` (`mode: max`)

## Local Workspace Runs (CPU Demo Subset: 60 Images, `rvf140k`)

The following measurements were directly logged in `outputs/reports/` on the 60-image `rvf140k` subset (`42` train / `9` val / `9` test) on CPU:

### Training Runs Observed

| Run Timestamp / ID | Model | Image Size | Best Epoch | Best Val AUC | Device | Report File |
|---|---|---|---|---|---|---|
| `xception_20261122_181641` | Xception | `299x299` | 5 | `0.750` (Val Acc `66.67%`) | CPU | Checkpoint metadata |
| `xception_20261123_210159` | Xception | `299x299` | 4 | `0.800` | CPU | `xception_20261123_210159_training_summary.json` |

### Compute Profile & Test Metrics (`outputs/reports/model_comparison.csv`)

| Model | Image Size | Params (M) | FLOPs (G) | Checkpoint (MB) | CPU Latency (ms/frame) | Throughput (FPS) | Notes |
|---|---|---|---|---|---|---|---|
| `EfficientNet-B0` | `224x224` | `4.01` | `0.44` | `16.0` | `48.86` | `20.5` | Test AUC `0.60`, Acc `55.56%` at `tau=0.50`; Acc `66.67%`, F1 `0.7273` at Youden optimal `tau=0.4942` (9-sample test set) |
| `Xception` | `299x299` | `20.81` | `9.39` | `83.2` | `228.58` | `4.4` | Reference metrics (`0.968` AUC / `91.2%` Acc) shown in `compare_models.py` fallback when `xception_test_metrics.json` is not yet generated |

> [!NOTE]
> The local CPU runs above used a 60-sample subset (`rvf140k`) for rapid pipeline verification. Full-scale training on FaceForensics++ (`c23`) and cross-dataset evaluation on Celeb-DF (`scripts/evaluate_cross.py`) require a GPU runtime (Colab/Kaggle) and full dataset downloads.

## Cross-Dataset Generalization Protocol

Configured via `configs/cross_dataset.yaml`:

1. Train on in-domain datasets (`FaceForensics++` c23).
2. Freeze threshold calibration on FF++ validation split.
3. Evaluate unseen identity/manipulation shifts on external test sets (`Celeb-DF-v2`, `DFDC`) via:
   ```bash
   python scripts/evaluate_cross.py --checkpoint outputs/checkpoints/xception_best.pt --model xception --config configs/cross_dataset.yaml
   ```
4. Track AUC drop between in-domain FF++ and cross-dataset Celeb-DF to quantify generalization gap.

## Re-Running Benchmarks Locally

```bash
# Evaluate EfficientNet-B0 on test split
python scripts/evaluate.py --model efficientnet_b0 --checkpoint outputs/checkpoints/efficientnet_b0_best.pt

# Evaluate Xception on test split
python scripts/evaluate.py --model xception --checkpoint outputs/checkpoints/xception_best.pt

# Generate updated comparison CSV, Markdown, and bar charts
python scripts/compare_models.py --config configs/default.yaml
```
