"""Encoder / decoder / joint model definitions.

Both variants studied in the thesis are produced by the same builders:

* ``use_fft=True``  -- the proposed model, which adds a Fourier-domain branch
  alongside the spatial one and fuses the two before the output layer.
* ``use_fft=False`` -- the spatial-only CNN baseline, i.e. the identical
  network with the frequency branch removed.
"""

from __future__ import annotations

from tensorflow.keras import layers
from tensorflow.keras.models import Model

from fftsteg.blocks import multiscale_conv, multiscale_stack, to_frequency, to_spatial

# Standard deviation of the Gaussian noise injected before the reveal network.
# Training the decoder on slightly corrupted stego images makes it tolerate
# real-world channel distortion instead of memorising exact pixel values.
NOISE_STDDEV = 0.01
DROPOUT_RATE = 0.02


def build_encoder(input_shape, use_fft: bool = True) -> Model:
    """Preparation + Hiding networks: (secret, cover) -> stego image.

    Inputs are ``[secret, cover, imag]``. ``imag`` is the imaginary companion
    of the cover image and is normally an all-zero tensor; it exists because
    the FFT needs a complex input.
    """
    input_s = layers.Input(shape=input_shape, name="secret")
    input_c = layers.Input(shape=input_shape, name="cover")
    input_j = layers.Input(shape=input_shape, name="imaginary")

    # Preparation network: re-encode the secret into a feature map that is
    # cheap for the hiding network to distribute over the cover.
    prepared = multiscale_stack(input_s, name="prep", depth=2)

    # Hiding network, spatial branch.
    hidden = layers.concatenate([input_c, prepared], name="hide_input")
    hidden = multiscale_stack(hidden, name="hide", depth=2)
    spatial = multiscale_conv(hidden, name="hide_out")

    if not use_fft:
        return Model([input_s, input_c, input_j], _to_image(spatial, "output_C"), name="Encoder")

    # Hiding network, frequency branch: the same features are also mixed into
    # the real and imaginary spectra of the cover image.
    cover_real, cover_imag = to_frequency(input_c, input_j)
    freq_real = multiscale_stack(
        layers.concatenate([cover_real, hidden], name="hide_real_input"),
        name="hide_real",
        depth=3,
    )
    freq_imag = multiscale_stack(
        layers.concatenate([cover_imag, hidden], name="hide_imag_input"),
        name="hide_imag",
        depth=3,
    )

    fused = layers.concatenate(
        [to_spatial(freq_real, freq_imag), spatial], name="hide_fused"
    )
    return Model([input_s, input_c, input_j], _to_image(fused, "output_C"), name="Encoder")


def build_decoder(input_shape, use_fft: bool = True) -> Model:
    """Reveal network: stego image -> recovered secret.

    Inputs are ``[stego, imag]``.
    """
    stego = layers.Input(shape=input_shape, name="stego")
    input_j = layers.Input(shape=input_shape, name="imaginary")

    noisy = layers.GaussianNoise(NOISE_STDDEV, name="stego_noise")(stego)
    noisy = layers.AlphaDropout(DROPOUT_RATE, name="stego_dropout")(noisy)
    spatial = multiscale_stack(noisy, name="reveal", depth=3)

    if not use_fft:
        return Model([stego, input_j], _to_image(spatial, "output_S"), name="Decoder")

    # The frequency branch reads the clean stego image: the augmentation above
    # is meant to harden the spatial path only.
    stego_real, stego_imag = to_frequency(stego, input_j)
    freq_real = multiscale_stack(stego_real, name="reveal_real", depth=3)
    freq_imag = multiscale_stack(stego_imag, name="reveal_imag", depth=3)

    fused = layers.concatenate(
        [to_spatial(freq_real, freq_imag), spatial], name="reveal_fused"
    )
    return Model([stego, input_j], _to_image(fused, "output_S"), name="Decoder")


def build_stego_model(input_shape, use_fft: bool = True, beta: float = 1.0, optimizer: str = "adam"):
    """Build and compile the encoder, the decoder, and the joint model.

    The joint model trains the encoder against a frozen copy of the decoder,
    while the decoder is trained separately on the encoder's output. Returns
    ``(encoder, decoder, joint)``.
    """
    from fftsteg.losses import make_full_loss, make_reveal_loss

    input_s = layers.Input(shape=input_shape, name="secret")
    input_c = layers.Input(shape=input_shape, name="cover")
    input_j = layers.Input(shape=input_shape, name="imaginary")

    encoder = build_encoder(input_shape, use_fft=use_fft)
    decoder = build_decoder(input_shape, use_fft=use_fft)
    decoder.compile(optimizer=optimizer, loss=make_reveal_loss(beta))
    decoder.trainable = False

    stego = encoder([input_s, input_c, input_j])
    revealed = decoder([stego, input_j])

    joint = Model(
        inputs=[input_s, input_c, input_j],
        outputs=layers.concatenate([revealed, stego], name="joint_output"),
        name="StegoAutoencoder",
    )
    joint.compile(optimizer=optimizer, loss=make_full_loss(beta))

    return encoder, decoder, joint


def _to_image(x, name: str):
    """Project a feature map back to a 3-channel image."""
    return layers.Conv2D(
        3, (3, 3), strides=(1, 1), padding="same", activation="relu", name=name
    )(x)
