"""
TorchScript inference predictor.

Provides a Python-side predictor for TorchScript models that mirrors
what tch-rs CModule does in Rust. Useful for validating model exports
before deploying to Rust, and for comparing Python vs Rust outputs.
"""

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch

logger = logging.getLogger(__name__)


class TorchScriptPredictor:
    """Loads and runs inference on a TorchScript (.pt) model.

    This class mirrors the inference workflow performed by tch-rs CModule
    in Rust: load a .pt file, run forward pass, apply softmax, extract
    top-k predictions.

    Example:
        >>> predictor = TorchScriptPredictor("model.pt", device="cpu")
        >>> probs = predictor.predict(input_tensor)
        >>> top_k = predictor.top_k(probs, k=5)
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = "cpu",
    ) -> None:
        """Load a TorchScript model from disk.

        Corresponds to ``CModule::load`` or ``CModule::load_on_device``
        in tch-rs.

        Args:
            model_path: Path to the TorchScript .pt file.
            device: Target device ("cpu" or "cuda").

        Raises:
            FileNotFoundError: If model_path does not exist.
            RuntimeError: If the .pt file cannot be loaded.
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self.device = torch.device(device)
        logger.info("Loading TorchScript model from %s onto %s...", model_path, device)
        self.model = torch.jit.load(str(model_path), map_location=self.device)
        self.model.eval()
        logger.info("Model loaded successfully.")

    def predict(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Run forward pass and return softmax probabilities.

        Corresponds to ``image.unsqueeze(0).apply(&model).softmax(-1, Kind::Float)``
        in the tch-rs JIT example.

        Args:
            input_tensor: Input tensor with batch dimension, e.g. [1, 3, 224, 224].

        Returns:
            Probability tensor after softmax on the last dimension.
        """
        input_tensor = input_tensor.to(self.device)
        with torch.no_grad():
            logits = self.model(input_tensor)
            probabilities = logits.softmax(dim=-1)
        return probabilities

    def predict_raw(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Run forward pass and return raw logits (no softmax).

        Args:
            input_tensor: Input tensor with batch dimension.

        Returns:
            Raw logits tensor.
        """
        input_tensor = input_tensor.to(self.device)
        with torch.no_grad():
            return self.model(input_tensor)

    def top_k(
        self,
        probabilities: torch.Tensor,
        k: int = 5,
        class_names: Optional[List[str]] = None,
    ) -> List[Tuple[float, str]]:
        """Extract top-k predictions from probability tensor.

        Corresponds to ``imagenet::top(&output, 5)`` in tch-rs.

        Args:
            probabilities: Probability tensor of shape [1, num_classes] or [num_classes].
            k: Number of top predictions to return.
            class_names: Optional list of class name strings. If None,
                class indices are returned as strings.

        Returns:
            List of (probability, class_name) tuples, sorted descending.
        """
        probs = probabilities.squeeze()
        values, indices = torch.topk(probs, k=min(k, probs.shape[-1]))

        results = []
        for prob, idx in zip(values.tolist(), indices.tolist()):
            name = class_names[idx] if class_names else str(idx)
            results.append((prob, name))
        return results

    def benchmark(
        self,
        input_tensor: torch.Tensor,
        num_runs: int = 10,
    ) -> float:
        """Measure average inference time in milliseconds.

        Mirrors the benchmarking pattern from the tch-rs jit-quantized example.

        Args:
            input_tensor: Input tensor with batch dimension.
            num_runs: Number of forward passes to average over.

        Returns:
            Average inference time in milliseconds.
        """
        input_tensor = input_tensor.to(self.device)

        # Warmup
        with torch.no_grad():
            self.model(input_tensor)

        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(num_runs):
                self.model(input_tensor)
        elapsed_ms = (time.perf_counter() - start) * 1000
        avg_ms = elapsed_ms / num_runs
        logger.info("Average inference time: %.2f ms (%d runs)", avg_ms, num_runs)
        return avg_ms
