"""Image preprocessing shared by training, evaluation and the API, so they can't drift apart."""

from __future__ import annotations

import numpy as np
from PIL import Image

IMAGE_SIZE = 160
# ImageNet statistics, because the pretrained backbones expect them.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(source) -> Image.Image:
    """Open a path or file-like object as an 8-bit grayscale image (the tiles are grayscale)."""
    return Image.open(source).convert("L")


def to_array(image: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize, repeat the gray channel 3 times and normalize. Returns float32 of shape (3, size, size)."""
    image = image.convert("L").resize((size, size), Image.BILINEAR)
    gray = np.asarray(image, dtype=np.float32) / 255.0
    rgb = np.repeat(gray[None, :, :], 3, axis=0)
    return (rgb - MEAN[:, None, None]) / STD[:, None, None]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)
