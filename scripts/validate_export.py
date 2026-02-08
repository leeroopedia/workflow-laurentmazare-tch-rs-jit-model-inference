#!/usr/bin/env python3
"""
Validate that a TorchScript export matches the original PyTorch model.

Compares outputs of the original model and the exported TorchScript
module on random inputs to verify export correctness.

Usage:
    python scripts/validate_export.py --model-name resnet18 --pt-path model.pt
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.exporter import TorchScriptExporter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "resnet18": torchvision.models.resnet18,
    "resnet34": torchvision.models.resnet34,
    "resnet50": torchvision.models.resnet50,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="resnet18",
        choices=list(MODEL_REGISTRY.keys()),
        help="Model architecture to validate against (default: resnet18)",
    )
    parser.add_argument(
        "--pt-path",
        type=str,
        required=True,
        help="Path to the exported TorchScript .pt file",
    )
    parser.add_argument(
        "--num-tests",
        type=int,
        default=5,
        help="Number of random inputs to test (default: 5)",
    )
    args = parser.parse_args()

    logger.info("Loading original %s model...", args.model_name)
    model = MODEL_REGISTRY[args.model_name](weights="DEFAULT")

    exporter = TorchScriptExporter(method="trace")

    all_passed = True
    for i in range(args.num_tests):
        test_input = torch.rand(1, 3, 224, 224)
        passed, max_diff = exporter.validate(model, args.pt_path, test_input)
        status = "PASS" if passed else "FAIL"
        logger.info("Test %d/%d: %s (max diff: %.2e)", i + 1, args.num_tests, status, max_diff)
        if not passed:
            all_passed = False

    if all_passed:
        logger.info("All %d validation tests PASSED.", args.num_tests)
    else:
        logger.error("Some validation tests FAILED.")
        sys.exit(1)


if __name__ == "__main__":
    main()
