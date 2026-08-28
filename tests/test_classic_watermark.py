"""Round-trip tests for the non-learned Fourier watermark.

These run on numpy alone, so they exercise the baseline without needing
TensorFlow or OpenCV installed.
"""

import numpy as np
import pytest

from fftsteg.classic_watermark import FourierWatermark


@pytest.fixture
def cover():
    rng = np.random.default_rng(0)
    return rng.uniform(0, 255, size=(32, 32, 3))


@pytest.fixture
def watermark():
    mark = np.zeros((8, 8, 3))
    mark[2:6, 2:6] = 255.0
    return mark


def test_embed_preserves_the_cover(cover, watermark):
    stego = FourierWatermark(alpha=1.0).embed(cover, watermark)
    assert stego.shape == cover.shape
    # A low embedding strength must stay visually close to the original.
    assert np.abs(stego - cover).mean() < 20.0


def test_extract_recovers_the_watermark(cover, watermark):
    scheme = FourierWatermark(alpha=15.0)
    stego = scheme.embed(cover, watermark)
    recovered = scheme.extract(cover, stego)

    # The watermark lands in the top-left block of the recovered map, in the
    # same layout it was supplied in.
    block = recovered[: watermark.shape[0], : watermark.shape[1]]
    assert np.corrcoef(block.ravel(), watermark.ravel())[0, 1] > 0.99


def test_extract_output_is_not_inverted(cover, watermark):
    scheme = FourierWatermark(alpha=15.0)
    recovered = scheme.extract(cover, scheme.embed(cover, watermark))
    assert recovered.max() > 0
