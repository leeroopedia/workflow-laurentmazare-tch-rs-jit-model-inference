"""Tests for image preprocessing utilities."""

import tempfile
from pathlib import Path

import pytest
import torch

from src.preprocessing.image import IMAGENET_MEAN, IMAGENET_STD


class TestPreprocessing:
    def test_imagenet_constants(self) -> None:
        assert len(IMAGENET_MEAN) == 3
        assert len(IMAGENET_STD) == 3
        assert all(0 < m < 1 for m in IMAGENET_MEAN)
        assert all(0 < s < 1 for s in IMAGENET_STD)

    def test_preprocess_imagenet(self, tmp_path: Path) -> None:
        """Test ImageNet preprocessing with a synthetic image."""
        try:
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow not installed")

        from src.preprocessing.image import preprocess_imagenet

        # Create a test image
        img = Image.new("RGB", (100, 150), color=(128, 64, 32))
        img_path = tmp_path / "test.jpg"
        img.save(str(img_path))

        tensor = preprocess_imagenet(str(img_path))
        assert tensor.shape == (1, 3, 224, 224)
        assert tensor.dtype == torch.float32

    def test_preprocess_image_custom_size(self, tmp_path: Path) -> None:
        """Test custom preprocessing with non-default size."""
        try:
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow not installed")

        from src.preprocessing.image import preprocess_image

        img = Image.new("RGB", (100, 100), color=(255, 0, 0))
        img_path = tmp_path / "test.png"
        img.save(str(img_path))

        tensor = preprocess_image(str(img_path), size=(128, 128))
        assert tensor.shape == (1, 3, 128, 128)
