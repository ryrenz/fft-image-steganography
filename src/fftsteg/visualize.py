"""Result plots: loss curves and the cover/secret comparison panel."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_loss(history, path: str | None = None):
    """Plot the per-epoch joint loss."""
    plt.figure()
    plt.plot(history)
    plt.title("Model loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    _finish(path)


def plot_panel(columns: dict[str, np.ndarray], num_rows: int = 6, path: str | None = None, seed=None):
    """Grid comparing the pipeline stages, one image pair per row.

    ``columns`` maps a column title to a batch of images; every batch must be
    indexable by the same sample indices.
    """
    rng = np.random.default_rng(seed)
    sample_count = next(iter(columns.values())).shape[0]
    indices = rng.choice(sample_count, size=min(num_rows, sample_count), replace=False)
    num_cols = len(columns)

    plt.figure(figsize=(2 * num_cols, 2 * len(indices)))
    for row, index in enumerate(indices):
        for col, (title, images) in enumerate(columns.items()):
            ax = plt.subplot(len(indices), num_cols, row * num_cols + col + 1)
            ax.imshow(np.clip(images[index], 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=9)
    plt.tight_layout()
    _finish(path)


def plot_error_histogram(cover_error, secret_error, path: str | None = None, scale: float = 255.0):
    """Distribution of per-pixel reconstruction error, cover beside secret.

    A well-behaved model concentrates almost all its mass near zero. A long
    right tail means a subset of pixels is carrying visible damage, which the
    averaged metrics hide.
    """
    fig = plt.figure(figsize=(15, 5))
    for index, (title, error) in enumerate(
        (("Distribution of error in the cover image", cover_error),
         ("Distribution of error in the secret image", secret_error))
    ):
        ax = fig.add_subplot(1, 2, index + 1)
        ax.hist(scale * error.ravel(), bins=100, density=True, alpha=0.75, facecolor="red")
        ax.set_title(title)
        ax.set_xlabel("Absolute error (0-255 scale)")
        ax.set_xlim(0, 250)
    plt.tight_layout()
    _finish(path)


def difference(a: np.ndarray, b: np.ndarray, enhance: float = 1.0) -> np.ndarray:
    """Absolute difference between two batches, optionally amplified."""
    return np.clip(np.abs(a - b) * enhance, 0.0, 1.0)


def _finish(path: str | None):
    if path:
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
