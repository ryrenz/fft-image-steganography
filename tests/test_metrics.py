"""Tests for the image quality metrics."""

import numpy as np
import pytest

from fftsteg.metrics import mse, psnr


def test_identical_images_score_perfectly():
    image = np.random.default_rng(0).uniform(0, 1, size=(16, 16, 3))
    assert mse(image, image) == 0.0
    assert psnr(image, image) == 100.0


def test_psnr_falls_as_error_grows():
    rng = np.random.default_rng(0)
    image = rng.uniform(0, 1, size=(16, 16, 3))
    slightly_off = image + rng.normal(0, 0.01, image.shape)
    badly_off = image + rng.normal(0, 0.1, image.shape)
    assert psnr(image, slightly_off) > psnr(image, badly_off)


def test_error_per_pixel_reads_on_a_255_scale():
    from fftsteg.metrics import error_per_pixel

    image = np.zeros((8, 8, 3))
    off_by_one_pixel_level = np.full((8, 8, 3), 1 / 255)
    assert error_per_pixel(image, image) == 0.0
    assert error_per_pixel(image, off_by_one_pixel_level) == pytest.approx(1.0)
