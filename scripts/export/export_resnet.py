#!/usr/bin/env python3
"""
Export a pretrained ResNet-18 model to TorchScript format.

This script traces a pretrained ResNet-18 through a sample input and saves
the resulting TorchScript module to disk. The exported .pt file can then
be loaded in Rust using the tch-rs CModule API.

Usage:
    python scripts/export/export_resnet.py --output model.pt
    python scripts/export/export_resnet.py --output model.pt --model resnet34
"""

import argparse
import logging
from pathlib import Path

import torch
import torchvision

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SUPPORTED_MODELS = {
    "resnet18": torchvision.models.resnet18,
    "resnet34": torchvision.models.resnet34,
    "resnet50": torchvision.models.resnet50,
}


def export_model(model_name: str, output_path: str) -> None:
    """Trace and save a pretrained torchvision model as TorchScript.

    Args:
        model_name: Name of the torchvision model to export.
        output_path: Filesystem path for the output .pt file.
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. "
            f"Choose from: {list(SUPPORTED_MODELS.keys())}"
        )

    logger.info("Loading pretrained %s...", model_name)
    model = SUPPORTED_MODELS[model_name](weights="DEFAULT")
    model.eval()

    logger.info("Tracing model with sample input [1, 3, 224, 224]...")
    example_input = torch.rand(1, 3, 224, 224)
    traced_module = torch.jit.trace(model, example_input)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    traced_module.save(str(output))
    logger.info("Saved TorchScript model to %s", output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a pretrained ResNet model to TorchScript format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        choices=list(SUPPORTED_MODELS.keys()),
        help="Model architecture to export (default: resnet18)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="model.pt",
        help="Output path for the TorchScript .pt file (default: model.pt)",
    )
    args = parser.parse_args()

    export_model(args.model, args.output)


if __name__ == "__main__":
    main()
