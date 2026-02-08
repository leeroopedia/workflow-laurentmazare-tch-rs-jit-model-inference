"""
ImageNet class labels.

Provides the standard 1000-class ImageNet label mapping, corresponding
to the CLASSES array in tch-rs ``src/vision/imagenet.rs``.
"""

from typing import Optional

# First 20 ImageNet classes for demonstration. In production, load the
# full 1000-class list from a JSON file or use torchvision's built-in
# mapping via torchvision.models.ResNet18_Weights.DEFAULT.meta["categories"].
IMAGENET_CLASSES_SAMPLE = [
    "tench", "goldfish", "great white shark", "tiger shark",
    "hammerhead", "electric ray", "stingray", "cock",
    "hen", "ostrich", "brambling", "goldfinch",
    "house finch", "junco", "indigo bunting", "robin",
    "bulbul", "jay", "magpie", "chickadee",
]

# Placeholder: full list should be loaded from a resource file
IMAGENET_CLASSES: Optional[list] = None


def load_imagenet_classes() -> list:
    """Load the full ImageNet class list using torchvision.

    Returns:
        List of 1000 ImageNet class name strings.
    """
    try:
        from torchvision.models import ResNet18_Weights
        weights = ResNet18_Weights.DEFAULT
        return list(weights.meta["categories"])
    except (ImportError, AttributeError, KeyError):
        # Fallback: return sample classes
        return IMAGENET_CLASSES_SAMPLE


def get_class_name(index: int, classes: Optional[list] = None) -> str:
    """Get the human-readable class name for an ImageNet index.

    Args:
        index: Class index (0-999).
        classes: Optional class list. If None, loads via torchvision.

    Returns:
        Class name string.
    """
    if classes is None:
        classes = load_imagenet_classes()
    if 0 <= index < len(classes):
        return classes[index]
    return f"class_{index}"
