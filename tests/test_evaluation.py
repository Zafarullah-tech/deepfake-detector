"""Unit tests for Phase 5 Evaluation and Benchmarking modules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from src.evaluation.benchmark import (
    benchmark_model_profile,
    measure_inference_latency_and_throughput,
)
from src.evaluation.metrics import (
    compute_binary_metrics,
    compute_per_method_metrics,
    find_optimal_threshold_youden,
    plot_confusion_matrix,
    plot_per_method_accuracy,
    plot_roc_curve,
)
from src.models.cnn import build_cnn_model

# ============================================================
# 1. Metrics & Optimal Threshold Tests
# ============================================================


def test_compute_binary_metrics_perfect():
    """Verify metrics calculation on a perfect separation case."""
    y_true = [0, 0, 1, 1]
    y_prob = [0.05, 0.15, 0.85, 0.95]

    metrics = compute_binary_metrics(y_true, y_prob, threshold=0.50)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["confusion_matrix"]["tp"] == 2
    assert metrics["confusion_matrix"]["tn"] == 2
    assert metrics["confusion_matrix"]["fp"] == 0
    assert metrics["confusion_matrix"]["fn"] == 0


def test_find_optimal_threshold_youden():
    """Verify Youden's J finds the separating cutoff."""
    y_true = [0, 0, 0, 1, 1, 1]
    y_prob = [0.1, 0.2, 0.3, 0.6, 0.7, 0.8]

    opt_th, max_j = find_optimal_threshold_youden(y_true, y_prob)

    assert 0.3 <= opt_th <= 0.6
    assert max_j == pytest.approx(1.0)


def test_compute_per_method_metrics():
    """Verify method breakdown aggregation."""
    df = pd.DataFrame(
        [
            {"label": 0, "probability": 0.1, "method": "youtube"},
            {"label": 0, "probability": 0.2, "method": "youtube"},
            {"label": 1, "probability": 0.8, "method": "deepfakes"},
            {"label": 1, "probability": 0.4, "method": "faceswap"},  # Misclassified at τ=0.5
        ]
    )

    res = compute_per_method_metrics(df, threshold=0.50)
    assert len(res) == 3

    yt = res[res["method"] == "youtube"].iloc[0]
    assert yt["accuracy"] == 1.0
    assert yt["samples"] == 2

    dfk = res[res["method"] == "deepfakes"].iloc[0]
    assert dfk["accuracy"] == 1.0

    fsw = res[res["method"] == "faceswap"].iloc[0]
    assert fsw["accuracy"] == 0.0


# ============================================================
# 2. Benchmarking Tests
# ============================================================


def test_measure_inference_latency():
    """Verify latency and throughput profiling."""
    model = build_cnn_model("efficientnet_b0", pretrained=False)
    timing = measure_inference_latency_and_throughput(
        model, input_size=(1, 3, 64, 64), device=torch.device("cpu"), num_warmup=2, num_runs=5
    )

    assert timing["latency_ms_mean"] > 0
    assert timing["throughput_fps"] > 0


def test_benchmark_model_profile(tmp_path: Path):
    """Verify benchmark_model_profile returns all required metrics."""
    model = build_cnn_model("efficientnet_b0", pretrained=False)
    dummy_ckpt = tmp_path / "model.pt"
    dummy_ckpt.write_bytes(b"0" * 1024 * 100)  # 100 KB

    profile = benchmark_model_profile(
        model,
        model_name="TestEffNet",
        image_size=64,
        checkpoint_path=dummy_ckpt,
        device=torch.device("cpu"),
        batch_size=1,
    )

    assert profile["model_name"] == "TestEffNet"
    assert profile["total_params_m"] > 0
    assert profile["latency_ms_per_frame"] > 0
    assert profile["checkpoint_size_mb"] >= 0


# ============================================================
# 3. Plotting Functions Tests
# ============================================================


def test_plotting_figures(tmp_path: Path):
    """Verify publication plotting functions generate valid image files."""
    y_true = [0, 0, 1, 1]
    y_prob = [0.2, 0.3, 0.7, 0.8]

    roc_png = tmp_path / "roc.png"
    cm_png = tmp_path / "cm.png"
    method_png = tmp_path / "method.png"

    plot_roc_curve(y_true, y_prob, roc_png, model_name="TestModel", optimal_threshold=0.5)
    assert roc_png.exists()
    assert Image.open(roc_png).size[0] > 0

    plot_confusion_matrix({"tn": 2, "fp": 0, "fn": 0, "tp": 2}, cm_png, model_name="TestModel")
    assert cm_png.exists()
    assert Image.open(cm_png).size[0] > 0

    df_method = pd.DataFrame(
        [
            {"method": "youtube", "accuracy": 1.0, "expected_label": 0},
            {"method": "deepfakes", "accuracy": 0.85, "expected_label": 1},
        ]
    )
    plot_per_method_accuracy(df_method, method_png, model_name="TestModel")
    assert method_png.exists()
    assert Image.open(method_png).size[0] > 0
