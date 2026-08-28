"""Loss functions for the reveal network and the joint model."""

from __future__ import annotations

import tensorflow.keras.backend as K


def make_reveal_loss(beta: float = 1.0):
    """Reveal loss: ``beta * ||S - S'||^2``."""

    def reveal_loss(s_true, s_pred):
        return beta * K.sum(K.square(s_true - s_pred))

    return reveal_loss


def make_full_loss(beta: float = 1.0):
    """Joint loss: ``||C - C'||^2 + beta * ||S - S'||^2``.

    The joint model concatenates the revealed secret and the stego cover on the
    channel axis, so both halves are unpacked here. ``beta`` trades secret
    recovery quality against cover imperceptibility.
    """

    def full_loss(y_true, y_pred):
        s_true, c_true = y_true[:, :, :, 0:3], y_true[:, :, :, 3:6]
        s_pred, c_pred = y_pred[:, :, :, 0:3], y_pred[:, :, :, 3:6]
        return K.sum(K.square(c_true - c_pred)) + beta * K.sum(K.square(s_true - s_pred))

    return full_loss
