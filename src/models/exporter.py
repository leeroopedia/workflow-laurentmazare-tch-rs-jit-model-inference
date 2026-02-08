"""
TorchScript model export utilities.

Provides a unified interface for exporting PyTorch models to TorchScript
format (.pt files) that can be loaded by tch-rs CModule in Rust.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn

logger = logging.getLogger(__name__)


class TorchScriptExporter:
    """Exports PyTorch models to TorchScript format for Rust consumption.

    Supports both tracing and scripting export methods. Tracing is preferred
    for models without data-dependent control flow; scripting handles
    dynamic control flow but requires type annotations.

    Example:
        >>> exporter = TorchScriptExporter(method="trace")
        >>> exporter.export(model, "model.pt", example_input=torch.rand(1, 3, 224, 224))
    """

    VALID_METHODS = ("trace", "script")

    def __init__(self, method: str = "trace") -> None:
        """Initialize the exporter.

        Args:
            method: Export method, either "trace" or "script".

        Raises:
            ValueError: If method is not "trace" or "script".
        """
        if method not in self.VALID_METHODS:
            raise ValueError(
                f"Invalid method '{method}'. Must be one of {self.VALID_METHODS}"
            )
        self.method = method

    def export(
        self,
        model: nn.Module,
        output_path: str,
        example_input: Optional[torch.Tensor] = None,
    ) -> Path:
        """Export a model to TorchScript format.

        Args:
            model: PyTorch model to export. Will be set to eval mode.
            output_path: Destination path for the .pt file.
            example_input: Required for tracing. A sample input tensor
                with the correct shape and dtype.

        Returns:
            Path to the exported .pt file.

        Raises:
            ValueError: If method is "trace" and no example_input is provided.
        """
        model.eval()
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        if self.method == "trace":
            if example_input is None:
                raise ValueError("example_input is required for tracing")
            logger.info("Tracing model with input shape %s...", list(example_input.shape))
            scripted = torch.jit.trace(model, example_input)
        else:
            logger.info("Scripting model...")
            scripted = torch.jit.script(model)

        scripted.save(str(output))
        logger.info("Exported TorchScript model to %s", output)
        return output

    def validate(self, model: nn.Module, pt_path: str, test_input: torch.Tensor) -> Tuple[bool, float]:
        """Validate that a TorchScript model matches the original.

        Loads the exported model and compares outputs to the original
        on a test input. Useful for verifying export correctness.

        Args:
            model: Original PyTorch model.
            pt_path: Path to the exported .pt file.
            test_input: Input tensor for comparison.

        Returns:
            Tuple of (match: bool, max_diff: float).
        """
        model.eval()
        loaded = torch.jit.load(pt_path)
        loaded.eval()

        with torch.no_grad():
            original_output = model(test_input)
            loaded_output = loaded(test_input)

        max_diff = (original_output - loaded_output).abs().max().item()
        matches = max_diff < 1e-5
        logger.info(
            "Validation %s (max diff: %.2e)",
            "PASSED" if matches else "FAILED",
            max_diff,
        )
        return matches, max_diff
