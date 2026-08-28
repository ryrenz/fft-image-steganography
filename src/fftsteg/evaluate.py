"""End-to-end evaluation: cover fidelity, secret recovery, robustness."""

from __future__ import annotations

import numpy as np

from fftsteg import attacks
from fftsteg.metrics import score_pairs

ATTACKS = {
    "noise": attacks.add_gaussian_noise,
    "jpeg": attacks.jpeg_recompress,
    "rotate": attacks.rotate,
}


def evaluate(encoder, decoder, secret, cover, imaginary, run_attacks: bool = True):
    """Score a trained pair and return both metrics and the intermediate images.

    Returns ``(report, images)`` where ``report`` maps a stage name to its
    SSIM / PSNR / MSE averages and ``images`` holds the tensors needed to draw
    the qualitative panel.
    """
    stego = encoder.predict([secret, cover, imaginary], verbose=0)
    revealed = decoder.predict([stego, imaginary], verbose=0)

    report = {
        # How well the stego image hides its payload from a human observer.
        "cover": score_pairs(cover, stego),
        # How faithfully the secret survives an undisturbed channel.
        "secret": score_pairs(secret, revealed),
    }
    images = {"cover": cover, "secret": secret, "stego": stego, "revealed": revealed}

    if not run_attacks:
        return report, images

    for name, attack in ATTACKS.items():
        attacked = attack(stego)
        recovered = decoder.predict([attacked, imaginary], verbose=0)
        # A rotated stego image reveals a rotated secret, so the reference is
        # rotated too -- otherwise the metric measures the rotation, not the
        # damage done to the payload.
        reference = attacks.rotate(secret) if name == "rotate" else secret
        report[name] = score_pairs(reference, recovered)
        images[f"{name}_stego"] = attacked
        images[f"{name}_revealed"] = recovered

    return report, images


def format_report(report: dict[str, dict[str, float]]) -> str:
    """Render an evaluation report as a fixed-width table."""
    lines = [
        f"{'stage':<10}{'SSIM':>10}{'PSNR (dB)':>12}{'MSE':>12}{'px err':>10}",
        "-" * 54,
    ]
    for stage, scores in report.items():
        lines.append(
            f"{stage:<10}{scores['ssim']:>10.4f}{scores['psnr']:>12.2f}"
            f"{scores['mse']:>12.6f}{scores['px_err']:>10.2f}"
        )
    return "\n".join(lines)


def panel_columns(images: dict[str, np.ndarray], enhance: float = 1.0):
    """Assemble the ordered columns of the qualitative comparison panel."""
    from fftsteg.visualize import difference

    columns = {
        "Cover": images["cover"],
        "Secret": images["secret"],
        "Stego": images["stego"],
        "Revealed": images["revealed"],
        "Diff": difference(images["revealed"], images["secret"], enhance),
    }
    for name in ATTACKS:
        key = f"{name}_revealed"
        if key in images:
            columns[f"Revealed ({name})"] = images[key]
    return columns
