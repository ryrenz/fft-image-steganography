"""Image quality metrics used to score cover fidelity and secret recovery."""

from __future__ import annotations

import numpy as np


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared error between two images in ``[0, 1]``."""
    return float(np.mean((a.astype("float64") - b.astype("float64")) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, max_value: float = 1.0) -> float:
    """Peak signal-to-noise ratio in dB. Returns 100 for identical images."""
    error = mse(a, b)
    if error == 0:
        return 100.0
    return float(20 * np.log10(max_value / np.sqrt(error)))


def error_per_pixel(a: np.ndarray, b: np.ndarray, scale: float = 255.0) -> float:
    """Root mean squared error expressed on a 0-255 pixel scale.

    This is the figure most of the deep-steganography literature reports, so
    it is the one to quote when comparing against published numbers: it reads
    directly as "the average pixel is off by this much".
    """
    return float(np.sqrt(np.mean(np.square(scale * (a.astype("float64") - b.astype("float64"))))))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity over a colour image."""
    from skimage.metrics import structural_similarity

    return float(
        structural_similarity(
            a.astype("float64"), b.astype("float64"), channel_axis=-1, data_range=1.0
        )
    )


def score_pairs(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Average SSIM / PSNR / MSE / per-pixel error over two image batches."""
    n = reference.shape[0]
    totals = {"ssim": 0.0, "psnr": 0.0, "mse": 0.0, "px_err": 0.0}
    for i in range(n):
        totals["ssim"] += ssim(reference[i], candidate[i])
        totals["psnr"] += psnr(reference[i], candidate[i])
        totals["mse"] += mse(reference[i], candidate[i])
        totals["px_err"] += error_per_pixel(reference[i], candidate[i])
    return {key: value / n for key, value in totals.items()}
