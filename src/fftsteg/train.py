"""Training loop for the encoder/decoder pair."""

from __future__ import annotations

import numpy as np
import tensorflow.keras.backend as K
from tqdm import tqdm


def lr_schedule(epoch: int) -> float:
    """Step decay taken from the thesis experiments."""
    if epoch < 200:
        return 0.001
    if epoch < 400:
        return 0.0003
    if epoch < 600:
        return 0.0001
    return 0.00003


def train(
    encoder,
    decoder,
    joint,
    secret: np.ndarray,
    cover: np.ndarray,
    imaginary: np.ndarray,
    epochs: int = 64,
    batch_size: int = 32,
    seed: int | None = None,
    verbose: bool = True,
):
    """Alternate between the joint model and the reveal network.

    Each batch takes two steps. First the joint model updates the encoder while
    the decoder is frozen, so the encoder learns to produce a stego image that
    is both close to the cover and decodable. Then the decoder is updated on
    its own against the encoder's current output, which keeps it tracking a
    moving target instead of overfitting one snapshot of the encoder.

    Returns the per-epoch mean joint loss.
    """
    rng = np.random.default_rng(seed)
    secret, cover = secret.copy(), cover.copy()
    n = secret.shape[0]
    history = []

    for epoch in range(epochs):
        # Re-pair secrets with covers every epoch so the model cannot latch on
        # to a fixed secret/cover association.
        rng.shuffle(secret)
        rng.shuffle(cover)

        lr = lr_schedule(epoch)
        K.set_value(joint.optimizer.lr, lr)
        K.set_value(decoder.optimizer.lr, lr)

        batches = range(0, n, batch_size)
        progress = tqdm(batches, mininterval=0, disable=not verbose)
        joint_losses, reveal_losses = [], []

        for start in progress:
            end = min(start + batch_size, n)
            batch_s, batch_c, batch_j = secret[start:end], cover[start:end], imaginary[start:end]

            stego = encoder.predict([batch_s, batch_c, batch_j], verbose=0)

            joint_losses.append(
                joint.train_on_batch(
                    x=[batch_s, batch_c, batch_j],
                    y=np.concatenate((batch_s, batch_c), axis=3),
                )
            )
            reveal_losses.append(decoder.train_on_batch(x=[stego, batch_j], y=batch_s))

            progress.set_description(
                f"Epoch {epoch + 1}/{epochs} | batch {start:5d}/{n} | "
                f"joint {np.mean(joint_losses):10.2f} | reveal {np.mean(reveal_losses):10.2f}"
            )

        history.append(float(np.mean(joint_losses)))

    return history
