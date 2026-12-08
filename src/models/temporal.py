"""Temporal sequence architectures (GRU / LSTM) for video-level Deepfake Detection.

Processes per-frame feature vectors or video clips (B, T, C, H, W) to capture
temporal inconsistencies and flicker across frames for video-level authenticity classification.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger("deepfake_detector.models.temporal")


class TemporalModel(nn.Module):
    """Temporal sequence model for deepfake video detection using GRU or LSTM.

    Can accept:
    - 5D tensors of shape (B, T, C, H, W) if a spatial backbone is attached.
    - 3D feature sequences of shape (B, T, feature_dim).
    - 4D tensors of shape (B, C, H, W) for single-frame inference compatibility.

    Args:
        spatial_backbone: Optional CNN model (e.g. DeepfakeCNN) with `extract_features()`
            or callable returning feature embeddings.
        feature_dim: Dimension of input feature vectors (inferred from backbone if provided).
        hidden_dim: Hidden dimension of the recurrent cells.
        num_layers: Number of recurrent layers.
        rnn_type: Type of recurrent network ('GRU' or 'LSTM').
        bidirectional: Whether the RNN is bidirectional.
        dropout: Dropout rate applied before the linear classification head.
        num_classes: Output logits count (1 for BCEWithLogitsLoss).
        pooling: How to aggregate sequence embeddings ('last', 'mean', or 'max').
    """

    def __init__(
        self,
        spatial_backbone: nn.Module | None = None,
        feature_dim: int | None = None,
        hidden_dim: int = 128,
        num_layers: int = 1,
        rnn_type: str = "GRU",
        bidirectional: bool = False,
        dropout: float = 0.3,
        num_classes: int = 1,
        pooling: str = "last",
    ) -> None:
        """Build recurrent temporal encoder (GRU/LSTM) and classification head."""
        super().__init__()
        self.spatial_backbone = spatial_backbone
        self.rnn_type = rnn_type.upper()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.dropout_p = dropout
        self.num_classes = num_classes
        self.pooling = pooling.lower()

        # Determine feature dimension
        if feature_dim is not None:
            self.feature_dim = feature_dim
        elif spatial_backbone is not None and hasattr(spatial_backbone, "num_features"):
            self.feature_dim = spatial_backbone.num_features
        else:
            self.feature_dim = 1280  # Default EfficientNet-B0 pooled feature dimension

        # Recurrent layer
        rnn_cls = nn.GRU if self.rnn_type == "GRU" else nn.LSTM
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.rnn = rnn_cls(
            input_size=self.feature_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=rnn_dropout,
        )

        # Classification head
        out_dim = self.hidden_dim * (2 if self.bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_p),
            nn.Linear(out_dim, self.num_classes),
        )

        logger.info(
            "TemporalModel initialized: type=%s, in_dim=%d, hidden_dim=%d, layers=%d, bidir=%s",
            self.rnn_type,
            self.feature_dim,
            self.hidden_dim,
            self.num_layers,
            self.bidirectional,
        )

    def extract_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial features using attached backbone.

        Args:
            x: Input frames of shape (N, C, H, W).

        Returns:
            Features of shape (N, feature_dim).
        """
        if self.spatial_backbone is None:
            raise RuntimeError("Cannot extract spatial features: no spatial_backbone provided.")

        if hasattr(self.spatial_backbone, "extract_features"):
            return self.spatial_backbone.extract_features(x)
        return self.spatial_backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through spatial backbone (if present) and recurrent network.

        Args:
            x: Input tensor. Can be:
               - (B, T, C, H, W): Batch of video clips.
               - (B, T, D): Batch of pre-extracted frame features.
               - (B, C, H, W): Batch of single frames (compatible with CNN forward).

        Returns:
            Logits of shape (B,) if num_classes == 1 else (B, num_classes).
        """
        if x.dim() == 5:
            # (B, T, C, H, W)
            b, t, c, h, w = x.shape
            x_flat = x.view(b * t, c, h, w)
            feats_flat = self.extract_spatial_features(x_flat)
            feats = feats_flat.view(b, t, -1)
        elif x.dim() == 4:
            # (B, C, H, W) -> treat as T=1
            feats_flat = self.extract_spatial_features(x)
            feats = feats_flat.unsqueeze(1)  # (B, 1, D)
        elif x.dim() == 3:
            # (B, T, D) -> directly features
            feats = x
        elif x.dim() == 2:
            # (B, D) -> single frame feature
            feats = x.unsqueeze(1)  # (B, 1, D)
        else:
            raise ValueError(f"Unsupported input dimension: {x.shape}")

        # RNN forward
        rnn_out, _ = self.rnn(feats)  # rnn_out: (B, T, hidden_dim * num_directions)

        # Aggregate temporal sequence
        if self.pooling == "mean":
            pooled = rnn_out.mean(dim=1)
        elif self.pooling == "max":
            pooled = rnn_out.max(dim=1)[0]
        else:
            # 'last' step
            pooled = rnn_out[:, -1, :]

        logits = self.classifier(pooled)
        return logits.squeeze(-1) if self.num_classes == 1 else logits

    def freeze_spatial(self) -> None:
        """Freeze spatial backbone parameters."""
        if self.spatial_backbone is not None:
            for p in self.spatial_backbone.parameters():
                p.requires_grad = False
            logger.info("Spatial backbone frozen in TemporalModel.")

    def unfreeze_spatial(self) -> None:
        """Unfreeze spatial backbone parameters."""
        if self.spatial_backbone is not None:
            for p in self.spatial_backbone.parameters():
                p.requires_grad = True
            logger.info("Spatial backbone unfrozen in TemporalModel.")


def build_temporal_model(
    spatial_backbone: nn.Module | None = None,
    feature_dim: int | None = None,
    hidden_dim: int = 128,
    num_layers: int = 1,
    rnn_type: str = "GRU",
    bidirectional: bool = False,
    dropout: float = 0.3,
    num_classes: int = 1,
    freeze_backbone: bool = False,
) -> TemporalModel:
    """Factory function to build a TemporalModel.

    Args:
        spatial_backbone: Pre-instantiated spatial CNN backbone.
        feature_dim: Input feature size.
        hidden_dim: RNN hidden state size.
        num_layers: Number of RNN layers.
        rnn_type: 'GRU' or 'LSTM'.
        bidirectional: Bidirectional RNN flag.
        dropout: Dropout rate.
        num_classes: Classification output classes.
        freeze_backbone: If True, freeze the spatial CNN backbone.

    Returns:
        Configured TemporalModel instance.
    """
    model = TemporalModel(
        spatial_backbone=spatial_backbone,
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        rnn_type=rnn_type,
        bidirectional=bidirectional,
        dropout=dropout,
        num_classes=num_classes,
    )
    if freeze_backbone and spatial_backbone is not None:
        model.freeze_spatial()
    return model
