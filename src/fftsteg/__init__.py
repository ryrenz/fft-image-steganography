"""Deep image steganography with an FFT frequency-domain branch.

Hide a full-colour secret image inside a cover image of the same size, using a
Preparation / Hiding / Reveal network trio (Baluja-style) that is optionally
extended with a Fourier-domain branch.

The model builders are exposed lazily so that importing the package -- or the
non-learned :mod:`fftsteg.classic_watermark` baseline -- does not pull in
TensorFlow.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_LAZY = {
    "build_encoder": "fftsteg.models",
    "build_decoder": "fftsteg.models",
    "build_stego_model": "fftsteg.models",
    "make_full_loss": "fftsteg.losses",
    "make_reveal_loss": "fftsteg.losses",
}

__all__ = [*_LAZY, "__version__"]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
