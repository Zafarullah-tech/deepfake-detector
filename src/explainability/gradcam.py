"""Grad‑CAM utilities for spatial deepfake detectors.

This module provides a lightweight, framework‑agnostic implementation of Grad‑CAM
that works with the EfficientNet‑B0 and Xception models used in the project.
It does **not** rely on external packages (e.g. `pytorch‑grad‑cam`) so it can be
run in the sandbox without internet access.

Key components
---------------
* ``GradCAM`` – class that registers forward and backward hooks on a target
  convolutional layer, computes class‑specific activation maps and upsamples them
  to the input resolution.
* ``get_target_layer`` – helper that selects an appropriate layer for a given
  model name.  For most timm models the *last* ``nn.Conv2d`` layer works well.
* ``overlay_heatmap`` – blends a heat‑map with the original face image using a
  colormap (default ``jet``) and an ``alpha`` blending factor.
* ``generate_frame_heatmaps`` – given a list of frame tensors, returns heat‑maps
  for the ``top_k`` most suspicious frames (based on the model's fake probability)
  and an averaged heat‑map across all frames.
* ``sanity_check`` – verifies that randomising model weights changes the
  produced heat‑map, which helps catch implementation errors.

All functions are fully typed and include docstrings for easy integration
into the rest of the code‑base.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _find_last_conv_layer(model: nn.Module) -> nn.Module:
    """Return the last ``nn.Conv2d`` layer in *model*.

    The function walks the module hierarchy in reverse order and returns the
    first encountered ``Conv2d``.  This heuristic works for the timm EfficientNet
    and Xception backbones used in this project.
    """
    for name, module in reversed(list(model.named_modules())):
        if isinstance(module, nn.Conv2d):
            logger.debug("Grad‑CAM target layer identified: %s", name)
            return module
    raise RuntimeError("No Conv2d layer found in model – cannot compute Grad‑CAM.")


def get_target_layer(model_name: str, model: nn.Module) -> nn.Module:
    """Select a target convolutional layer for *model*.

    For the current project the most informative layer is the final convolution
    before the global pooling.  Tim‑M models expose the layers as regular
    ``nn.Module`` attributes, so we simply return the *last* Conv2d.
    ``model_name`` is kept for future extensibility (e.g. custom Xception
    implementation may need a hard‑coded name).
    """
    # Currently we treat all timm backbones uniformly.
    return _find_last_conv_layer(model)


class GradCAM:
    """Grad‑CAM implementation.

    Parameters
    ----------
    model: nn.Module
        The pretrained CNN (EfficientNet‑B0 or Xception).
    target_layer: nn.Module
        Layer on which to register hooks.  Usually the last convolutional layer.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """Initialize Grad-CAM in eval mode and attach forward/backward hooks."""
        self.model = model.eval()
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        # Register hooks
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Attach activation and gradient capture hooks onto ``target_layer``."""

        def forward_hook(module: nn.Module, inp: tuple[torch.Tensor], out: torch.Tensor):
            """Save forward feature maps from target convolution."""
            self.activations = out.detach()

        def backward_hook(
            module: nn.Module, grad_in: tuple[torch.Tensor], grad_out: tuple[torch.Tensor]
        ):
            """Save backpropagated gradients w.r.t. target convolution output."""
            # grad_out is a tuple; the first element contains gradients w.r.t. the output
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
        logger.debug("Hooks registered on %s", self.target_layer)

    def generate_cam(
        self, input_tensor: torch.Tensor, target_class: int | None = None
    ) -> np.ndarray:
        """Generate a class‑activation map.

        Parameters
        ----------
        input_tensor: torch.Tensor
            Image (or batch) tensor of shape ``(B, C, H, W)``.
        target_class: int, optional
            Index of the class for which the CAM is computed.  If ``None`` the
            class with highest logit is used.

        Returns
        -------
        np.ndarray
            Heat‑map of shape ``(H, W)`` with values in ``[0, 1]``.
        """
        if input_tensor.ndim != 4:
            raise ValueError("input_tensor must be a 4‑D batch tensor (B, C, H, W)")
        # Forward pass
        logits = self.model(input_tensor)
        if logits.ndim == 1:
            logits = logits.unsqueeze(-1)  # ensure (B, 1)

        # Backward pass for target class
        self.model.zero_grad()
        if logits.shape[1] == 1:
            # Binary classification (positive logit = fake)
            loss = logits.sum()
        else:
            if target_class is None:
                target_class = logits.argmax(dim=1)[0].item()
            loss = logits[:, target_class].sum()

        loss.backward(retain_graph=True)
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Hooks did not capture activations/gradients.")
        # Compute weights: global average pooling of gradients over spatial dims
        grads = self.gradients  # shape: (B, C, H', W')
        pooled_grads = torch.mean(grads, dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        # Weighted combination of forward activations
        cam = torch.relu(
            torch.sum(pooled_grads * self.activations, dim=1, keepdim=True)
        )  # (B, 1, H', W')
        # Upsample to input size
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1)  # (B, H, W)
        # Normalise per‑image to [0, 1]
        cam_min = cam.view(cam.size(0), -1).min(dim=1)[0].view(-1, 1, 1)
        cam_max = cam.view(cam.size(0), -1).max(dim=1)[0].view(-1, 1, 1)
        cam_norm = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        # Return first element (batch size 1 assumed for typical usage)
        return cam_norm[0].cpu().numpy()


def overlay_heatmap(face_img: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Overlay a Grad‑CAM heat‑map on a face image.

    Parameters
    ----------
    face_img: np.ndarray
        Original RGB image ``(H, W, 3)`` in ``uint8`` format.
    cam: np.ndarray
        Normalised heat‑map ``(H, W)`` with values in ``[0, 1]``.
    alpha: float, default 0.4
        Blending factor – larger values make the heat‑map more prominent.

    Returns
    -------
    np.ndarray
        RGB image with the heat‑map blended onto the original image.
    """
    if face_img.dtype != np.uint8:
        raise ValueError("face_img must be uint8 RGB array")
    if cam.shape != face_img.shape[:2]:
        cam = cv2.resize(cam, (face_img.shape[1], face_img.shape[0]))
    # Convert heat‑map to a colour map (BGR for OpenCV)
    heatmap_uint8 = np.uint8(255 * cam)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)  # BGR
    # Convert face_img to BGR for blending, then back to RGB at the end
    face_bgr = cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)
    blended = cv2.addWeighted(heatmap_color, alpha, face_bgr, 1 - alpha, 0)
    overlay_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
    return overlay_rgb


def generate_frame_heatmaps(
    model: nn.Module,
    frames: list[torch.Tensor],
    top_k: int = 5,
    device: torch.device | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Generate Grad‑CAM heat‑maps for video frames.

    The function computes the model's fake‑probability for each frame, selects the
    ``top_k`` frames with the highest probability (most suspicious), generates a
    heat‑map for each of those frames, and also returns an averaged heat‑map over
    the whole video.

    Parameters
    ----------
    model: nn.Module
        Spatial CNN (EfficientNet‑B0 or Xception).
    frames: List[torch.Tensor]
        List of pre‑processed frame tensors ``(C, H, W)``.
    top_k: int, default 5
        Number of most‑suspicious frames to visualise.
    device: torch.device, optional
        Device on which inference should run.  If ``None`` the model's existing
        device is used.

    Returns
    -------
    Tuple[List[np.ndarray], np.ndarray]
        * List of heat‑maps for the selected top‑k frames.
        * Averaged heat‑map across *all* frames.
    """
    if device is None:
        device = next(model.parameters()).device
    model = model.to(device)
    target_layer = get_target_layer(model_name="", model=model)  # name not needed for heuristic
    gradcam = GradCAM(model, target_layer)

    # Normalize each frame tensor to shape (C, H, W)
    clean_frames = []
    for f in frames:
        if f.ndim == 4 and f.shape[0] == 1:
            clean_frames.append(f.squeeze(0))
        elif f.ndim == 3:
            clean_frames.append(f)
        else:
            clean_frames.append(f.view(3, f.shape[-2], f.shape[-1]))

    # Prepare batch tensor for probability scoring (T, C, H, W)
    batch = torch.stack(clean_frames).to(device)
    with torch.no_grad():
        logits = model(batch)
        probs = torch.sigmoid(logits).flatten()
    # Identify top‑k indices
    topk_vals, topk_idx = torch.topk(probs, k=min(top_k, len(clean_frames)))
    topk_idx = topk_idx.tolist()

    heatmaps_topk: list[np.ndarray] = []
    for idx in topk_idx:
        cam = gradcam.generate_cam(clean_frames[idx].unsqueeze(0).to(device))
        heatmaps_topk.append(cam)

    # Average CAM over all frames (simple mean of per‑frame cams)
    cams_all = []
    for frame in clean_frames:
        cam = gradcam.generate_cam(frame.unsqueeze(0).to(device))
        cams_all.append(cam)
    avg_cam = np.mean(cams_all, axis=0)
    # Normalise averaged cam to [0,1]
    avg_cam = (avg_cam - avg_cam.min()) / (avg_cam.max() - avg_cam.min() + 1e-8)

    return heatmaps_topk, avg_cam


def sanity_check(model: nn.Module, input_tensor: torch.Tensor) -> bool:
    """Check that the heat‑map changes when the model weights are randomised.

    The function:
    1. Computes a CAM with the original weights.
    2. Randomises the model's parameters.
    3. Computes a second CAM.
    4. Returns ``True`` if the two CAMs differ significantly (L2 distance > 0.1).
    This helps ensure that the Grad‑CAM implementation is correctly tied to the
    model's gradients.
    """
    target_layer = get_target_layer(model_name="", model=model)
    gradcam = GradCAM(model, target_layer)
    cam_orig = gradcam.generate_cam(input_tensor)
    # Randomise weights (preserve architecture)
    for p in model.parameters():
        if p.requires_grad:
            nn.init.normal_(p, mean=0.0, std=0.02)
    cam_rand = gradcam.generate_cam(input_tensor)
    diff = np.linalg.norm(cam_orig - cam_rand)
    logger.info("Sanity-check CAM L2 difference: %.4f", diff)
    return bool(diff > 0.1)
