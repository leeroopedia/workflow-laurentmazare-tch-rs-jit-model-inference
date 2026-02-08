"""
Image preprocessing for TorchScript model inference.

Provides preprocessing functions that replicate the same normalization
and resizing applied by tch-rs imagenet::load_image_and_resize224,
ensuring consistency between Python export validation and Rust inference.
"""

import logging
from pathlib import Path
from typing import Tuple, Union

import torch
from torchvision import transforms

logger = logging.getLogger(__name__)

# Standard ImageNet normalization values, matching tch-rs imagenet module
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def preprocess_imagenet(
    image_path: Union[str, Path],
    size: int = 224,
) -> torch.Tensor:
    """Load and preprocess an image using ImageNet normalization.

    Replicates the preprocessing done by tch-rs
    ``imagenet::load_image_and_resize224``: resize to (size, size),
    convert to float32, normalize with ImageNet mean/std.

    Args:
        image_path: Path to the image file (jpg, png, etc.).
        size: Target spatial dimension (default 224).

    Returns:
        Tensor of shape [1, 3, size, size], float32, ImageNet-normalized.
    """
    from PIL import Image

    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image)
    return tensor.unsqueeze(0)  # Add batch dimension


def preprocess_image(
    image_path: Union[str, Path],
    size: Tuple[int, int] = (224, 224),
    mean: Tuple[float, ...] = tuple(IMAGENET_MEAN),
    std: Tuple[float, ...] = tuple(IMAGENET_STD),
) -> torch.Tensor:
    """Load and preprocess an image with custom normalization.

    Args:
        image_path: Path to the image file.
        size: Target (height, width) tuple.
        mean: Channel-wise mean for normalization.
        std: Channel-wise standard deviation for normalization.

    Returns:
        Tensor of shape [1, C, H, W], float32, normalized.
    """
    from PIL import Image

    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=list(mean), std=list(std)),
    ])

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image)
    return tensor.unsqueeze(0)
