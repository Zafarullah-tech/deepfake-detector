"""Explainability utilities for the Deepfake Detector project.
Exports the GradCAM class and helper functions.
"""

from .gradcam import (
    GradCAM,
    generate_frame_heatmaps,
    get_target_layer,
    overlay_heatmap,
    sanity_check,
)

__all__ = [
    "GradCAM",
    "generate_frame_heatmaps",
    "get_target_layer",
    "overlay_heatmap",
    "sanity_check",
]
