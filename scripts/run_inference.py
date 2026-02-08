#!/usr/bin/env python3
"""
Run inference with a TorchScript model (Python-side validation).

Loads a TorchScript .pt model and runs it on an image, replicating
the inference workflow that tch-rs CModule performs in Rust. Use this
to validate your exported model before deploying to Rust.

Usage:
    python scripts/run_inference.py --model model.pt --image cat.jpg
    python scripts/run_inference.py --model model.pt --image cat.jpg --device cuda --top-k 10
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.predictor import TorchScriptPredictor
from src.preprocessing.image import preprocess_imagenet
from src.utils.imagenet_classes import load_imagenet_classes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the TorchScript .pt model file",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to an input image (jpg, png, etc.)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run inference on (default: cpu)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top predictions to display (default: 5)",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run inference benchmark (average over 10 runs)",
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU.")
        args.device = "cpu"

    # Step 1: Load model (mirrors CModule::load / CModule::load_on_device)
    predictor = TorchScriptPredictor(args.model, device=args.device)

    # Step 2: Preprocess image (mirrors imagenet::load_image_and_resize224)
    logger.info("Preprocessing image: %s", args.image)
    input_tensor = preprocess_imagenet(args.image)

    # Step 3: Run forward pass + softmax (mirrors apply(&model).softmax(-1, Kind::Float))
    probabilities = predictor.predict(input_tensor)

    # Step 4: Extract top-k (mirrors imagenet::top(&output, k))
    class_names = load_imagenet_classes()
    top_predictions = predictor.top_k(probabilities, k=args.top_k, class_names=class_names)

    print(f"\nTop {args.top_k} Predictions:")
    print("-" * 60)
    for probability, class_name in top_predictions:
        print(f"  {class_name:50s} {100.0 * probability:5.2f}%")

    # Optional: benchmark
    if args.benchmark:
        print()
        avg_ms = predictor.benchmark(input_tensor, num_runs=10)
        print(f"Average inference time: {avg_ms:.2f} ms")


if __name__ == "__main__":
    main()
