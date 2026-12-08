"""Export trained DeepfakeCNN models to TorchScript or ONNX for CPU optimization.

Usage:
    python scripts/export_model.py --model efficientnet_b0 --format torchscript
    python scripts/export_model.py --model xception --format onnx --checkpoint outputs/checkpoints/xception_best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.cnn import build_cnn_model
from src.utils.checkpoint import load_checkpoint
from src.utils.logger import get_logger

logger = get_logger("deepfake_detector.export_model")


def export_torchscript(
    model: torch.nn.Module,
    output_path: Path,
    image_size: int = 224,
) -> Path:
    """Trace and freeze a spatial model into TorchScript for optimized CPU inference."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval().cpu()
    dummy = torch.randn(1, 3, image_size, image_size)
    with torch.inference_mode():
        traced = torch.jit.trace(model, dummy)
        frozen = torch.jit.freeze(traced)
        frozen.save(str(output_path))
    logger.info("Saved TorchScript model to %s", output_path)
    return output_path


def export_onnx(
    model: torch.nn.Module,
    output_path: Path,
    image_size: int = 224,
    opset_version: int = 17,
) -> Path:
    """Export a spatial model to ONNX format with dynamic batch axis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval().cpu()
    dummy = torch.randn(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    logger.info("Saved ONNX model to %s", output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model export."""
    parser = argparse.ArgumentParser(description="Export CNN detector to TorchScript or ONNX.")
    parser.add_argument(
        "--model",
        type=str,
        default="efficientnet_b0",
        choices=["efficientnet_b0", "efficientnet", "xception", "legacy_xception"],
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint .pt path")
    parser.add_argument(
        "--format",
        type=str,
        default="torchscript",
        choices=["torchscript", "onnx"],
    )
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    return parser.parse_args()


def main() -> None:
    """Build model, optionally load weights, and export to requested runtime format."""
    args = parse_args()
    img_size = 299 if "xception" in args.model.lower() else 224
    model = build_cnn_model(model_name=args.model, pretrained=False, num_classes=1)

    if args.checkpoint:
        load_checkpoint(args.checkpoint, model=model, map_location="cpu")

    ext = "ts.pt" if args.format == "torchscript" else "onnx"
    default_out = Path("outputs/checkpoints") / f"{args.model}_{ext}"
    out_path = Path(args.output) if args.output else default_out

    if args.format == "torchscript":
        export_torchscript(model, out_path, image_size=img_size)
    else:
        export_onnx(model, out_path, image_size=img_size)


if __name__ == "__main__":
    main()
