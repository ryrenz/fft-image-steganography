"""Command line entry point: ``python -m fftsteg ...``."""

from __future__ import annotations

import argparse
import json
import os


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fftsteg", description="Train and evaluate FFT-domain deep image steganography."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("train", help="train a model and evaluate it")
    run.add_argument("--data-dir", default="./tiny-imagenet-200", help="Tiny ImageNet root")
    run.add_argument("--images-per-class", type=int, default=10)
    run.add_argument("--epochs", type=int, default=64)
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--beta", type=float, default=1.0, help="weight of the secret loss term")
    run.add_argument(
        "--no-fft",
        dest="use_fft",
        action="store_false",
        help="train the spatial-only CNN baseline instead of the FFT model",
    )
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--output-dir", default="./runs", help="where to write weights and figures")
    run.add_argument("--no-attacks", dest="attacks", action="store_false")

    summary = sub.add_parser("summary", help="print the network topology and exit")
    summary.add_argument("--no-fft", dest="use_fft", action="store_false")
    summary.add_argument("--size", type=int, default=64, help="input edge length in pixels")

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "summary":
        from fftsteg.models import build_decoder, build_encoder

        shape = (args.size, args.size, 3)
        build_encoder(shape, use_fft=args.use_fft).summary()
        build_decoder(shape, use_fft=args.use_fft).summary()
        return 0

    from fftsteg.data import load_tiny_imagenet, split_cover_secret
    from fftsteg.evaluate import evaluate, format_report, panel_columns
    from fftsteg.models import build_stego_model
    from fftsteg.train import train
    from fftsteg.visualize import plot_error_histogram, plot_loss, plot_panel

    variant = "fft" if args.use_fft else "baseline"
    out_dir = os.path.join(args.output_dir, variant)
    os.makedirs(out_dir, exist_ok=True)

    train_images, _ = load_tiny_imagenet(
        args.data_dir, images_per_class=args.images_per_class, seed=args.seed
    )
    secret, cover, imaginary = split_cover_secret(train_images)
    print(f"{secret.shape[0]} secret/cover pairs of shape {secret.shape[1:]}")

    encoder, decoder, joint = build_stego_model(secret.shape[1:], use_fft=args.use_fft, beta=args.beta)
    history = train(
        encoder,
        decoder,
        joint,
        secret,
        cover,
        imaginary,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    encoder.save_weights(os.path.join(out_dir, "encoder.h5"))
    decoder.save_weights(os.path.join(out_dir, "decoder.h5"))
    plot_loss(history, path=os.path.join(out_dir, "loss.png"))

    report, images = evaluate(encoder, decoder, secret, cover, imaginary, run_attacks=args.attacks)
    print(format_report(report))
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump({"history": history, "metrics": report}, handle, indent=2)
    plot_panel(panel_columns(images), path=os.path.join(out_dir, "panel.png"), seed=args.seed)
    plot_error_histogram(
        abs(images["stego"] - images["cover"]),
        abs(images["revealed"] - images["secret"]),
        path=os.path.join(out_dir, "error_histogram.png"),
    )

    print(f"artifacts written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
