"""Channel distortions applied to stego images to test robustness.

A steganographic scheme is only useful if the secret survives the transport
channel. These three attacks stand in for the most common ones: sensor/
transmission noise, lossy re-compression, and geometric editing.
"""

from __future__ import annotations

import tempfile

import numpy as np
import skimage.io
import skimage.transform
import skimage.util


def add_gaussian_noise(images: np.ndarray) -> np.ndarray:
    """Additive Gaussian noise at scikit-image's default variance."""
    return np.stack([skimage.util.random_noise(img, mode="gaussian") for img in images]).astype(
        "float32"
    )


def jpeg_recompress(images: np.ndarray, quality: int = 75) -> np.ndarray:
    """Round-trip each image through JPEG encoding."""
    out = np.zeros_like(images, dtype="float32")
    with tempfile.NamedTemporaryFile(suffix=".jpg") as handle:
        for i, img in enumerate(images):
            skimage.io.imsave(handle.name, _as_uint8(img), quality=quality)
            out[i] = skimage.io.imread(handle.name) / 255.0
    return out


def rotate(images: np.ndarray, angle: float = 45.0) -> np.ndarray:
    """Rotate each image about its centre."""
    return np.stack([skimage.transform.rotate(img, angle=angle) for img in images]).astype(
        "float32"
    )


def _as_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255).round().astype("uint8")
