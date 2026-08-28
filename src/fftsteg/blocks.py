"""Shared building blocks for the encoder and decoder networks."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

# Filter counts per kernel size, kept identical to the original thesis model.
MULTISCALE_FILTERS = ((50, 3), (10, 4), (5, 5))


def multiscale_conv(x, name: str):
    """One multi-scale convolution block.

    Applies 3x3 / 4x4 / 5x5 convolutions in parallel and concatenates them, so
    the network sees several receptive-field sizes at once. This is the single
    repeated unit the whole architecture is built from.
    """
    branches = [
        layers.Conv2D(
            filters,
            (kernel, kernel),
            strides=(1, 1),
            padding="same",
            activation="relu",
            name=f"{name}_{kernel}x{kernel}",
        )(x)
        for filters, kernel in MULTISCALE_FILTERS
    ]
    return layers.concatenate(branches, name=f"{name}_concat")


def multiscale_stack(x, name: str, depth: int):
    """`depth` multi-scale blocks applied back to back."""
    for i in range(depth):
        x = multiscale_conv(x, name=f"{name}{i}")
    return x


def to_frequency(real, imag):
    """2-D FFT of a real tensor paired with an imaginary part.

    Returns the real and imaginary components as two float tensors so they can
    be fed to ordinary Conv2D layers.

    Note: `tf.signal.fft2d` transforms the *last two* axes. With NHWC inputs
    those axes are width and channel, not height and width. This is inherited
    from the original thesis implementation and is preserved deliberately so
    published numbers remain reproducible -- see the README section
    "Known quirks".
    """
    spectrum = tf.signal.fft2d(tf.complex(real, imag))
    return tf.math.real(spectrum), tf.math.imag(spectrum)


def to_spatial(real, imag):
    """Inverse of :func:`to_frequency`, keeping only the real part."""
    return tf.math.real(tf.signal.ifft2d(tf.complex(real, imag)))
