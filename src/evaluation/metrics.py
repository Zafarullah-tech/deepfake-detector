"""Evaluation metrics and publication-quality visualization routines for Deepfake Detection.

Computes:
- Binary classification metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Specificity.
- Optimal decision threshold selection using Youden's J statistic.
- Per-manipulation-method accuracy breakdown.
- Publication-grade ROC curves and Confusion Matrix plots (DPI=300, colorblind-safe).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger("deepfake_detector.evaluation.metrics")

# Publication-grade Matplotlib aesthetic styling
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

# Colorblind-friendly palette
PALETTE = {
    "real": "#1b9e77",  # Teal green
    "fake": "#d95f02",  # Orange red
    "neutral": "#7570b3",  # Purple
    "primary": "#2b5c8f",  # Deep navy
    "accent": "#e7298a",  # Magenta
}


def find_optimal_threshold_youden(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
) -> tuple[float, float]:
    """Find the optimal decision threshold that maximizes Youden's J statistic.

    J = Sensitivity + Specificity - 1 = TPR - FPR.

    Args:
        y_true: Binary ground-truth labels (0 for real, 1 for fake).
        y_prob: Predicted probabilities for the positive class (fake).

    Returns:
        Tuple of (optimal_threshold, max_youden_j).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    if len(np.unique(y_true_arr)) < 2:
        return 0.5, 0.0

    fpr, tpr, thresholds = roc_curve(y_true_arr, y_prob_arr)
    j_scores = tpr - fpr

    best_idx = int(np.argmax(j_scores))
    optimal_threshold = float(thresholds[best_idx])
    # Clamp threshold to [0.0, 1.0] (roc_curve can return threshold > 1 for index 0)
    optimal_threshold = min(max(optimal_threshold, 0.01), 0.99)
    max_j = float(j_scores[best_idx])

    logger.info("Optimal threshold via Youden's J: %.4f (J=%.4f)", optimal_threshold, max_j)
    return optimal_threshold, max_j


def compute_binary_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics.

    Args:
        y_true: Ground truth binary labels (0 for real, 1 for fake).
        y_prob: Predicted fake probabilities in [0.0, 1.0].
        threshold: Classification cutoff threshold for assigning positive class.

    Returns:
        Dictionary of computed metrics.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    # ROC-AUC
    has_both_classes = len(np.unique(y_true_arr)) > 1
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.5

    # Accuracy, Precision, Recall, F1
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="binary", zero_division=0
    )

    # Confusion matrix: tn, fp, fn, tp
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": acc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "specificity": specificity,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def compute_per_method_metrics(
    df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compute performance metrics grouped by manipulation method or source.

    Args:
        df: DataFrame containing columns ['label', 'probability', 'method'].
        threshold: Decision threshold.

    Returns:
        DataFrame with columns: ['method', 'samples', 'accuracy', 'mean_fake_prob'].
    """
    records: list[dict[str, Any]] = []

    for method, grp in df.groupby("method"):
        y_true = grp["label"].values
        y_prob = grp["probability"].values
        y_pred = (y_prob >= threshold).astype(int)

        acc = float(accuracy_score(y_true, y_pred))
        records.append(
            {
                "method": str(method),
                "samples": len(grp),
                "accuracy": round(acc, 4),
                "mean_fake_prob": round(float(np.mean(y_prob)), 4),
                "expected_label": int(grp["label"].iloc[0]),
            }
        )

    result_df = (
        pd.DataFrame(records).sort_values(by="samples", ascending=False).reset_index(drop=True)
    )
    return result_df


# ============================================================
# Publication-Quality Plotting Functions
# ============================================================


def plot_roc_curve(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    output_path: str | Path,
    model_name: str = "Model",
    optimal_threshold: float | None = None,
) -> None:
    """Plot publication-quality ROC curve with optimal operating threshold marker."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    fig, ax = plt.subplots(figsize=(6.5, 6), dpi=300)

    if len(np.unique(y_true_arr)) > 1:
        fpr, tpr, thresholds = roc_curve(y_true_arr, y_prob_arr)
        auc = roc_auc_score(y_true_arr, y_prob_arr)

        ax.plot(
            fpr,
            tpr,
            color=PALETTE["primary"],
            lw=2.5,
            label=f"{model_name} (AUC = {auc:.4f})",
        )

        # Highlight optimal threshold if provided or calculated
        if optimal_threshold is not None:
            # Find closest threshold on curve
            idx = int(np.argmin(np.abs(thresholds - optimal_threshold)))
            ax.scatter(
                [fpr[idx]],
                [tpr[idx]],
                color=PALETTE["accent"],
                s=80,
                zorder=5,
                label=f"Youden's J Operating Point (τ = {optimal_threshold:.2f})",
            )
    else:
        ax.plot(
            [0, 1], [0, 1], color=PALETTE["primary"], lw=2, label=f"{model_name} (AUC = 0.5000)"
        )

    # Diagonal random guess baseline
    ax.plot(
        [0, 1],
        [0, 1],
        color="#95a5a6",
        lw=1.5,
        linestyle="--",
        label="Random Classifier (AUC = 0.50)",
    )

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, weight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, weight="bold")
    ax.set_title(
        f"Receiver Operating Characteristic (ROC) - {model_name}",
        fontsize=13,
        weight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved ROC curve figure to: %s", output_path)


def plot_confusion_matrix(
    cm_dict_or_array: dict[str, int] | np.ndarray,
    output_path: str | Path,
    model_name: str = "Model",
    class_names: tuple[str, str] = ("Authentic (Real)", "Manipulated (Fake)"),
) -> None:
    """Plot publication-quality confusion matrix with raw counts and normalized percentages."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(cm_dict_or_array, dict):
        cm = np.array(
            [
                [cm_dict_or_array["tn"], cm_dict_or_array["fp"]],
                [cm_dict_or_array["fn"], cm_dict_or_array["tp"]],
            ]
        )
    else:
        cm = np.asarray(cm_dict_or_array)

    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1e-12)

    # Format annotations: "count\n(percentage)"
    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            annot[i, j] = f"{cm[i, j]:,}\n({cm_norm[i, j] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        ax=ax,
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=1.2,
        linecolor="white",
        annot_kws={"size": 11, "weight": "bold"},
    )

    ax.set_xlabel("Predicted Label", fontsize=11, weight="bold", labelpad=8)
    ax.set_ylabel("True Ground Truth", fontsize=11, weight="bold", labelpad=8)
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=13, weight="bold", pad=12)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix figure to: %s", output_path)


def plot_per_method_accuracy(
    method_df: pd.DataFrame,
    output_path: str | Path,
    model_name: str = "Model",
) -> None:
    """Plot bar chart comparing accuracy across manipulation methods."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)

    # Distinguish Real vs Fake methods by color
    colors = [
        PALETTE["real"] if row["expected_label"] == 0 else PALETTE["fake"]
        for _, row in method_df.iterrows()
    ]

    bars = ax.barh(
        method_df["method"],
        method_df["accuracy"] * 100,
        color=colors,
        edgecolor="black",
        linewidth=0.8,
    )

    ax.set_xlim([0, 105])
    ax.set_xlabel("Detection Accuracy (%)", fontsize=11, weight="bold")
    ax.set_title(
        f"Per-Method Detection Accuracy - {model_name}", fontsize=13, weight="bold", pad=12
    )
    ax.grid(axis="x", linestyle="--", alpha=0.6)

    # Add data labels at the end of each bar
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}%",
            va="center",
            fontsize=9,
            weight="bold",
        )

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved per-method accuracy figure to: %s", output_path)
