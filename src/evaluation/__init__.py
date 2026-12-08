"""Evaluation metrics, visualization, and benchmarking modules."""

from .benchmark import (
    benchmark_model_profile,
    measure_checkpoint_size_mb,
    measure_inference_latency_and_throughput,
    measure_peak_memory_mb,
)
from .metrics import (
    compute_binary_metrics,
    compute_per_method_metrics,
    find_optimal_threshold_youden,
    plot_confusion_matrix,
    plot_per_method_accuracy,
    plot_roc_curve,
)

__all__ = [
    # Metrics & Thresholds
    "compute_binary_metrics",
    "find_optimal_threshold_youden",
    "compute_per_method_metrics",
    # Plotting
    "plot_roc_curve",
    "plot_confusion_matrix",
    "plot_per_method_accuracy",
    # Benchmarking
    "measure_inference_latency_and_throughput",
    "measure_peak_memory_mb",
    "measure_checkpoint_size_mb",
    "benchmark_model_profile",
]
