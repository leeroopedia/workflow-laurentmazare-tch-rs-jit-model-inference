"""Tests for the TorchScript model exporter."""

import tempfile
from pathlib import Path

import pytest
import torch
from torch import nn

from src.models.exporter import TorchScriptExporter


class SimpleModel(nn.Module):
    """Minimal model for testing exports."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TestTorchScriptExporter:
    def test_init_valid_methods(self) -> None:
        assert TorchScriptExporter("trace").method == "trace"
        assert TorchScriptExporter("script").method == "script"

    def test_init_invalid_method(self) -> None:
        with pytest.raises(ValueError, match="Invalid method"):
            TorchScriptExporter("invalid")

    def test_export_trace(self, tmp_path: Path) -> None:
        model = SimpleModel()
        exporter = TorchScriptExporter("trace")
        output = tmp_path / "model.pt"

        result = exporter.export(
            model, str(output), example_input=torch.rand(1, 10)
        )
        assert result.exists()
        assert result.stat().st_size > 0

        # Verify the exported model is loadable
        loaded = torch.jit.load(str(result))
        test_input = torch.rand(1, 10)
        with torch.no_grad():
            output_tensor = loaded(test_input)
        assert output_tensor.shape == (1, 5)

    def test_export_script(self, tmp_path: Path) -> None:
        model = SimpleModel()
        exporter = TorchScriptExporter("script")
        output = tmp_path / "model.pt"

        result = exporter.export(model, str(output))
        assert result.exists()

    def test_export_trace_requires_input(self, tmp_path: Path) -> None:
        model = SimpleModel()
        exporter = TorchScriptExporter("trace")
        with pytest.raises(ValueError, match="example_input is required"):
            exporter.export(model, str(tmp_path / "model.pt"))

    def test_validate_matching(self, tmp_path: Path) -> None:
        model = SimpleModel()
        exporter = TorchScriptExporter("trace")
        pt_path = str(tmp_path / "model.pt")

        example = torch.rand(1, 10)
        exporter.export(model, pt_path, example_input=example)

        test_input = torch.rand(1, 10)
        matches, max_diff = exporter.validate(model, pt_path, test_input)
        assert matches
        assert max_diff < 1e-5
