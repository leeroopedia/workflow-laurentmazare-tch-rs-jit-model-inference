"""Tests for the TorchScript inference predictor."""

from pathlib import Path

import pytest
import torch
from torch import nn

from src.inference.predictor import TorchScriptPredictor


class SimpleClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    """Create a temporary TorchScript model file."""
    model = SimpleClassifier()
    model.eval()
    traced = torch.jit.trace(model, torch.rand(1, 10))
    path = tmp_path / "test_model.pt"
    traced.save(str(path))
    return path


class TestTorchScriptPredictor:
    def test_load_model(self, model_path: Path) -> None:
        predictor = TorchScriptPredictor(str(model_path))
        assert predictor.device == torch.device("cpu")

    def test_load_missing_model(self) -> None:
        with pytest.raises(FileNotFoundError, match="Model file not found"):
            TorchScriptPredictor("/nonexistent/model.pt")

    def test_predict(self, model_path: Path) -> None:
        predictor = TorchScriptPredictor(str(model_path))
        input_tensor = torch.rand(1, 10)
        probs = predictor.predict(input_tensor)
        assert probs.shape == (1, 5)
        # Softmax output should sum to ~1.0
        assert abs(probs.sum().item() - 1.0) < 1e-5

    def test_predict_raw(self, model_path: Path) -> None:
        predictor = TorchScriptPredictor(str(model_path))
        input_tensor = torch.rand(1, 10)
        logits = predictor.predict_raw(input_tensor)
        assert logits.shape == (1, 5)

    def test_top_k(self, model_path: Path) -> None:
        predictor = TorchScriptPredictor(str(model_path))
        input_tensor = torch.rand(1, 10)
        probs = predictor.predict(input_tensor)

        results = predictor.top_k(probs, k=3)
        assert len(results) == 3
        # Probabilities should be descending
        assert results[0][0] >= results[1][0] >= results[2][0]

    def test_top_k_with_names(self, model_path: Path) -> None:
        predictor = TorchScriptPredictor(str(model_path))
        input_tensor = torch.rand(1, 10)
        probs = predictor.predict(input_tensor)

        class_names = ["cat", "dog", "bird", "fish", "horse"]
        results = predictor.top_k(probs, k=2, class_names=class_names)
        assert len(results) == 2
        assert all(name in class_names for _, name in results)

    def test_benchmark(self, model_path: Path) -> None:
        predictor = TorchScriptPredictor(str(model_path))
        input_tensor = torch.rand(1, 10)
        avg_ms = predictor.benchmark(input_tensor, num_runs=3)
        assert avg_ms > 0
