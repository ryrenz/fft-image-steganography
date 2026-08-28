"""Classic (non-learned) FFT watermarking, used as the reference baseline.

The watermark is scattered over the cover's Fourier spectrum with a
permutation seeded by the image size, then added at strength ``alpha``.
Extraction subtracts the spectra of the original and watermarked images and
undoes the permutation, so it requires the original image -- this is a
non-blind scheme, which is exactly the limitation the learned models remove.
"""

from __future__ import annotations

import random

import numpy as np


class FourierWatermark:
    """Embed and extract an image watermark in the Fourier domain."""

    def __init__(self, alpha: float = 15.0):
        self.alpha = alpha

    def embed(self, cover: np.ndarray, watermark: np.ndarray) -> np.ndarray:
        """Return ``cover`` with ``watermark`` added to its spectrum."""
        scattered = self._scatter(watermark, cover.shape)
        spectrum = np.fft.fft2(cover) + self.alpha * scattered
        return np.real(np.fft.ifft2(spectrum))

    def extract(self, original: np.ndarray, watermarked: np.ndarray) -> np.ndarray:
        """Recover the watermark from a cover/watermarked pair."""
        height, width = original.shape[:2]
        # watermarked - original, not the other way round: the residual has to
        # come out positive or every value clips to zero when it is written
        # back as an image.
        residual = np.real(
            (np.fft.fft2(watermarked) - np.fft.fft2(original)) / self.alpha
        )
        rows, cols = self._permutation(height, width)
        recovered = np.zeros_like(residual)
        for i in range(height // 2):
            for j in range(width):
                recovered[rows[i]][cols[j]] = residual[i][j]
        return recovered

    def _scatter(self, watermark: np.ndarray, shape) -> np.ndarray:
        """Spread the watermark over a spectrum-shaped, centrally symmetric map.

        A real image has a conjugate-symmetric spectrum, so the watermark has
        to be mirrored about the centre or the inverse transform picks up an
        imaginary component and the cover visibly degrades.
        """
        height, width = shape[:2]
        wm_height, wm_width = watermark.shape[:2]
        rows, cols = self._permutation(height, width)
        scattered = np.zeros(shape)
        for i in range(height // 2):
            for j in range(width):
                if rows[i] < wm_height and cols[j] < wm_width:
                    scattered[i][j] = watermark[rows[i]][cols[j]]
                    scattered[height - 1 - i][width - 1 - j] = scattered[i][j]
        return scattered

    @staticmethod
    def _permutation(height: int, width: int):
        """Position shuffle shared by embed and extract.

        Seeding on the image size makes the permutation reproducible without
        storing a key alongside the image.
        """
        rng = random.Random(height + width)
        rows, cols = list(range(height // 2)), list(range(width))
        rng.shuffle(rows)
        rng.shuffle(cols)
        return rows, cols


def embed_file(cover_path: str, watermark_path: str, output_path: str, alpha: float = 15.0) -> None:
    """File-level convenience wrapper around :meth:`FourierWatermark.embed`."""
    import cv2

    cover = cv2.imread(cover_path)
    watermark = cv2.imread(watermark_path)
    if cover is None or watermark is None:
        raise FileNotFoundError("could not read cover or watermark image")
    result = FourierWatermark(alpha).embed(cover, watermark)
    cv2.imwrite(output_path, result, [int(cv2.IMWRITE_JPEG_QUALITY), 100])


def extract_file(original_path: str, watermarked_path: str, output_path: str, alpha: float = 15.0) -> None:
    """File-level convenience wrapper around :meth:`FourierWatermark.extract`."""
    import cv2

    original = cv2.imread(original_path)
    watermarked = cv2.imread(watermarked_path)
    if original is None or watermarked is None:
        raise FileNotFoundError("could not read original or watermarked image")
    result = FourierWatermark(alpha).extract(original, watermarked)
    cv2.imwrite(output_path, result, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
