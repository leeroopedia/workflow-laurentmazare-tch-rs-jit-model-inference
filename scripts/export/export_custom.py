#!/usr/bin/env python3
"""
Export a custom PyTorch model to TorchScript format.

Demonstrates both tracing and scripting approaches for exporting models.
Use this as a template for exporting your own architectures.

Usage:
    python scripts/export/export_custom.py --method trace --output custom_model.pt
    python scripts/export/export_custom.py --method script --output custom_model.pt
"""

import argparse
import logging

import torch
from torch import nn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class DemoClassifier(nn.Module):
    """Simple CNN classifier for demonstration purposes.

    Architecture matches a small MNIST-style model that can be exported
    and loaded in Rust for inference or continued training.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.BatchNorm2d(1),
            nn.Conv2d(1, 8, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.5),
            nn.Linear(16 * 28 * 28, 100),
            nn.ReLU(inplace=True),
            nn.Linear(100, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def export_via_trace(model: nn.Module, output_path: str) -> None:
    """Export model using torch.jit.trace.

    Tracing records operations by executing the model on a sample input.
    Best for models without data-dependent control flow.

    Args:
        model: The PyTorch model to export.
        output_path: Path for the output .pt file.
    """
    model.eval()
    example_input = torch.rand(1, 1, 28, 28)
    logger.info("Tracing model with sample input [1, 1, 28, 28]...")
    traced = torch.jit.trace(model, example_input)
    traced.save(output_path)
    logger.info("Saved traced model to %s", output_path)


def export_via_script(model: nn.Module, output_path: str) -> None:
    """Export model using torch.jit.script.

    Scripting compiles the Python code directly, preserving control flow.
    Required for models with data-dependent branches or loops.

    Args:
        model: The PyTorch model to export.
        output_path: Path for the output .pt file.
    """
    model.eval()
    logger.info("Scripting model...")
    scripted = torch.jit.script(model)
    scripted.save(output_path)
    logger.info("Saved scripted model to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a custom model to TorchScript format.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--method",
        type=str,
        default="trace",
        choices=["trace", "script"],
        help="Export method: 'trace' for torch.jit.trace, 'script' for torch.jit.script (default: trace)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="custom_model.pt",
        help="Output path for the TorchScript .pt file (default: custom_model.pt)",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=10,
        help="Number of output classes (default: 10)",
    )
    args = parser.parse_args()

    model = DemoClassifier(num_classes=args.num_classes)
    logger.info("Created DemoClassifier with %d output classes", args.num_classes)

    if args.method == "trace":
        export_via_trace(model, args.output)
    else:
        export_via_script(model, args.output)


if __name__ == "__main__":
    main()
