"""Single-frame spatial CNN architectures for Deepfake Detection.

Wraps timm pretrained models ('efficientnet_b0' and 'xception') with:
- ImageNet pretrained weights.
- Custom classification head: Dropout + Linear -> 1 logit (for BCEWithLogitsLoss).
- extract_features() returning the pooled spatial embedding vector.
- Backbone freeze/unfreeze support for two-stage fine-tuning.
- Parameter counting and FLOPs estimation.
"""

from __future__ import annotations

import logging

import timm
import torch
import torch.nn as nn

try:
    import thop
except ImportError:  # pragma: no cover
    thop = None

logger = logging.getLogger("deepfake_detector.models.cnn")

# Supported model architectures and their canonical timm identifiers
SUPPORTED_CNN_MODELS = {
    "efficientnet_b0": "efficientnet_b0",
    "efficientnet": "efficientnet_b0",
    "xception": "legacy_xception",  # Classic Chollet Xception used in FaceForensics++ benchmark
    "legacy_xception": "legacy_xception",
}


class DeepfakeCNN(nn.Module):
    """Deepfake spatial CNN detector wrapping a timm backbone.

    Args:
        model_name: Architecture name ('efficientnet_b0' or 'xception').
        pretrained: If True, initializes with ImageNet pretrained weights.
        dropout: Dropout probability before the final linear classifier.
        num_classes: Number of output logits (1 for binary BCEWithLogitsLoss).
    """

    def __init__(
        self,
        model_name: str = "efficientnet_b0",
        pretrained: bool = True,
        dropout: float = 0.3,
        num_classes: int = 1,
    ) -> None:
        """Initialize timm spatial backbone and binary linear classification head."""
        super().__init__()
        model_key = model_name.lower().replace("-", "_")
        if model_key not in SUPPORTED_CNN_MODELS:
            raise ValueError(
                f"Unsupported model: '{model_name}'. Choose from: {list(SUPPORTED_CNN_MODELS.keys())}"
            )
        self.timm_model_name = SUPPORTED_CNN_MODELS[model_key]
        self.model_name = model_key
        self.num_classes = num_classes
        self.dropout_p = dropout

        # 1. Instantiate backbone with pooled feature output (num_classes=0)
        logger.info(
            "Creating timm backbone '%s' (pretrained=%s, dropout=%.2f)",
            self.timm_model_name,
            pretrained,
            dropout,
        )
        self.backbone = timm.create_model(
            self.timm_model_name,
            pretrained=pretrained,
            num_classes=0,  # removes original classification head, returns pooled features
        )

        # 2. Extract feature dimension
        self.num_features: int = getattr(self.backbone, "num_features", None)
        if self.num_features is None:
            # Fallback probe
            dummy = torch.zeros(1, 3, 224, 224)
            with torch.no_grad():
                self.num_features = self.backbone(dummy).shape[-1]

        logger.info("Backbone pooled feature dimension: %d", self.num_features)

        # 3. Custom classification head: Dropout -> Linear -> 1 logit
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_p),
            nn.Linear(self.num_features, self.num_classes),
        )

        # Target layer for Grad-CAM explainability (used in Phase 8)
        self._target_cam_layer = self._identify_cam_target_layer()

    def _identify_cam_target_layer(self) -> nn.Module | None:
        """Identify the final convolutional layer for Grad-CAM."""
        if "efficientnet" in self.model_name:
            if hasattr(self.backbone, "conv_head"):
                return self.backbone.conv_head
            if hasattr(self.backbone, "blocks"):
                return self.backbone.blocks[-1]
        elif "xception" in self.model_name:
            if hasattr(self.backbone, "conv4"):
                return self.backbone.conv4
            if hasattr(self.backbone, "act4"):
                return self.backbone.act4
        return None

    def get_cam_target_layer(self) -> nn.Module | None:
        """Return the target convolutional layer for Grad-CAM generation."""
        return self._target_cam_layer

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract global pooled feature representations before the classification head.

        Args:
            x: Input image tensor of shape (B, C, H, W).

        Returns:
            Pooled feature embeddings of shape (B, num_features).
        """
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass computing binary logits.

        Args:
            x: Input image tensor of shape (B, C, H, W).

        Returns:
            Unnormalized logits of shape (B, 1) or (B,).
        """
        feats = self.extract_features(x)
        logits = self.classifier(feats)
        return logits.squeeze(-1) if self.num_classes == 1 else logits

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters so only the custom classifier head is updated."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.classifier.parameters():
            param.requires_grad = True
        logger.info("Backbone frozen. Only classifier head is trainable.")

    def unfreeze_backbone(self) -> None:
        """Unfreeze all parameters in the network for end-to-end fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("Backbone unfrozen. Entire network is trainable.")


def build_cnn_model(
    model_name: str = "efficientnet_b0",
    pretrained: bool = True,
    dropout: float = 0.3,
    num_classes: int = 1,
    freeze_backbone: bool = False,
) -> DeepfakeCNN:
    """Factory function to build a DeepfakeCNN detector.

    Args:
        model_name: Architecture name ('efficientnet_b0' or 'xception').
        pretrained: If True, initializes backbone with ImageNet weights.
        dropout: Classifier dropout rate.
        num_classes: Output logits count (default 1).
        freeze_backbone: If True, freezes backbone initially for stage-1 training.

    Returns:
        Configured DeepfakeCNN instance.
    """
    model = DeepfakeCNN(
        model_name=model_name,
        pretrained=pretrained,
        dropout=dropout,
        num_classes=num_classes,
    )
    if freeze_backbone:
        model.freeze_backbone()
    return model


def get_model_flops_and_params(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
    device: str | torch.device = "cpu",
) -> tuple[int, int, int | None]:
    """Compute total parameter count, trainable parameter count, and approximate FLOPs/MACs.

    Args:
        model: PyTorch model.
        input_size: Dummy input shape (B, C, H, W).
        device: Device to place dummy tensor on.

    Returns:
        Tuple of (total_params, trainable_params, macs_or_flops).
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    flops_count: int | None = None
    if thop is not None:
        try:
            device = torch.device(device)
            dummy_input = torch.randn(*input_size, device=device)
            model_eval = model.to(device).eval()
            macs, _ = thop.profile(model_eval, inputs=(dummy_input,), verbose=False)
            flops_count = int(macs)
        except Exception as e:
            logger.debug("Could not compute FLOPs using thop: %s", e)

    return total_params, trainable_params, flops_count
