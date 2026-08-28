"""Tiny ImageNet loading and cover/secret pairing."""

from __future__ import annotations

import os
import random

import numpy as np
from tensorflow.keras.preprocessing import image

DEFAULT_DATA_DIR = "./tiny-imagenet-200"


def load_tiny_imagenet(
    data_dir: str = DEFAULT_DATA_DIR,
    images_per_class: int = 10,
    num_test_images: int = 50,
    seed: int | None = None,
):
    """Load a subset of Tiny ImageNet as float arrays scaled to ``[0, 1]``.

    Only a slice of the dataset is read: the model is fully convolutional and
    trains on 64x64 crops, so a few thousand images is enough to reproduce the
    thesis results without materialising the full 100k-image set in memory.

    Returns ``(train, test)`` arrays of shape ``(n, 64, 64, 3)``.
    """
    rng = random.Random(seed)
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test", "images")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(
            f"Tiny ImageNet not found at {data_dir!r}. Download it from "
            "http://cs231n.stanford.edu/tiny-imagenet-200.zip and unzip it there."
        )

    train = []
    for class_name in sorted(os.listdir(train_dir)):
        class_dir = os.path.join(train_dir, class_name, "images")
        if not os.path.isdir(class_dir):
            continue
        names = sorted(os.listdir(class_dir))
        rng.shuffle(names)
        for name in names[:images_per_class]:
            train.append(_load_rgb(os.path.join(class_dir, name)))
    rng.shuffle(train)

    test = []
    if os.path.isdir(test_dir):
        names = sorted(os.listdir(test_dir))
        rng.shuffle(names)
        for name in names[:num_test_images]:
            test.append(_load_rgb(os.path.join(test_dir, name)))

    return np.array(train) / 255.0, np.array(test) / 255.0


def split_cover_secret(images: np.ndarray):
    """Split one image array into secret, cover and imaginary-part tensors.

    The first half of the set carries the secrets and the second half the
    covers, which keeps the two roles drawn from the same distribution. The
    third return value is the all-zero imaginary companion required by the FFT
    layers.
    """
    half = images.shape[0] // 2
    secret = images[:half]
    cover = images[half : 2 * half]
    imaginary = np.zeros_like(secret, dtype=np.float32)
    return secret, cover, imaginary


def _load_rgb(path: str) -> np.ndarray:
    return image.img_to_array(image.load_img(path, color_mode="rgb"))
