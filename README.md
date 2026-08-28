<h1 align="center">FFT Image Steganography</h1>

<p align="center">
  <em>Hide a full-colour image inside another image — with a Fourier-domain branch that keeps the cover cleaner.</em>
</p>

<p align="center">
  <a href="./README.zh-CN.md">中文</a> · <a href="./README.md">English</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white" alt="Keras" />
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/scikit--image-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-image" />
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License" />
</p>

## Introduction

Image steganography hides one image inside another. A convolutional encoder takes a **cover** image and a **secret** image of the same size and produces a **stego** image that should look identical to the cover; a decoder takes only the stego image back and reconstructs the secret. Everything lives in the pixels — there is no side channel, no header, no extra bytes.

The catch is *where* in the image the payload ends up. A purely spatial network learns to scatter the secret across fine-grained pixel detail, which is exactly what a lossy channel throws away first: JPEG quantises it, noise drowns it, resampling smears it. This project adds a **Fourier-domain branch** to both the hiding and the reveal network. The cover is transformed with `tf.signal.fft2d`, the secret's features are mixed into the real and imaginary spectra by their own convolution stacks, and the result is transformed back and fused with the spatial branch before the output layer. The frequency path gives the encoder somewhere else to put the payload, and the fusion lets it choose per image.

Both models in the study are produced by the same builders — passing `use_fft=False` deletes the frequency branch and leaves a spatial-only CNN, so the ablation is a flag rather than a forked copy of the code. On Tiny ImageNet at 64 epochs the frequency branch is worth about **+5.8 dB of cover PSNR** over that baseline.

> **Origin and status.** This is the code behind a 2022 undergraduate thesis, recovered from an old machine and refactored from five near-duplicate 500-line scripts into the package you see here. It is research code: reproducible, documented, and honest about its rough edges (see [Known quirks](#known-quirks)) — but it is not a security product. Steganography is not encryption, and nothing here has been evaluated against a modern steganalysis detector.

## Results

Tiny ImageNet, 64×64 RGB, one secret per cover. Cover fidelity is measured between the cover and the stego image — the higher it is, the less there is for an observer to notice.

| Epochs | FFT SSIM ↑ | Baseline SSIM ↑ | FFT PSNR ↑ | Baseline PSNR ↑ | FFT MSE ↓ | Baseline MSE ↓ |
|---|---|---|---|---|---|---|
| 4 | 0.8026 | 0.7721 | 18.77 dB | 13.44 dB | 0.0147 | 0.0167 |
| 16 | 0.9253 | 0.8789 | 24.41 dB | 18.03 dB | 0.0045 | 0.0060 |
| **64** | **0.9407** | 0.9110 | **25.72 dB** | 19.93 dB | **0.0036** | 0.0040 |

The frequency branch leads at every checkpoint, by 5.3 / 6.4 / 5.8 dB — the gap is
established early rather than being a late-training artifact.

> **These figures are recomputed, not copied.** The 2022 scripts printed PSNR as
> `10·log₁₀(MAX/MSE)` with `MAX = 255` while the images were scaled to `[0, 1]` —
> two compounding errors that inflated every value by exactly `10·log₁₀(255) =
> 24.07 dB`, and reported MSE summed over three channels but divided by only
> `H×W`. The offset is constant per image, so the corrected column above is the
> original measurement minus 24.07 dB, and MSE divided by 3. **The comparison
> between the two models is unaffected** — both used the same formula — but the
> absolute values in the thesis output should not be quoted. See
> [Known quirks](#known-quirks).

Qualitative panel for the FFT model — cover, secret, stego, and the secret recovered from a clean, noised, re-compressed, and rotated stego image, plus per-pixel difference maps:

![FFT model qualitative results](./docs/assets/fft-cnn-qualitative.png)

The spatial-only baseline, same columns. Note the colour fringing in its stego column: the payload is sitting in the pixels, and it shows.

![Baseline qualitative results](./docs/assets/cnn-baseline-qualitative.png)

<details>
<summary>Training loss curves</summary>

| FFT branch | Spatial-only baseline |
|---|---|
| ![](./docs/assets/fft-cnn-loss.png) | ![](./docs/assets/cnn-baseline-loss.png) |

</details>

Robustness numbers under noise, JPEG and rotation are **not** reproduced here on purpose: the 2022 evaluation script accumulated those metrics into reused variables and the printed values are not trustworthy. The aggregation is fixed in `fftsteg.evaluate`, so rerunning the training produces clean ones — see [Known quirks](#known-quirks).

## Quick Start

### Prerequisites

- Python 3.8–3.10 (TensorFlow 2.7 does not build on newer versions)
- ~750 MB of free disk: the dataset is a 237 MB download that unpacks to ~475 MB
- A CUDA-capable GPU is strongly recommended. The original runs used
  **CUDA 11.3 + cuDNN 8.2** on Windows; both come from NVIDIA
  ([CUDA Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive),
  [cuDNN archive](https://developer.nvidia.com/rdp/cudnn-archive), free account
  required). If you are on a different TensorFlow version, check its
  [tested build configurations](https://www.tensorflow.org/install/source#gpu)
  for the matching CUDA/cuDNN pair rather than reusing these numbers.

Nothing else needs to be fetched by hand: every dependency comes from the files
in [Install](#install), and the dataset from [Get the dataset](#get-the-dataset)
below. If you run the trainer without the dataset in place, it fails with the
download URL in the error message.

### Install

```bash
git clone https://github.com/ryrenz/fft-image-steganography.git
cd fft-image-steganography
pip install -r requirements.txt
pip install -e .
```

To reproduce the published numbers rather than just run the code, use the
environment the experiments were actually run in — Python 3.8.12,
TensorFlow 2.7.0, pinned to the build string:

```bash
conda env create -f environment.yaml && conda activate TF
# or, pip only:
pip install -r requirements-lock.txt
```

<details>
<summary>Which dependency file should I use?</summary>

| File | Contents | Use it when |
|---|---|---|
| `requirements.txt` | 6 direct imports, minimum versions | Normal install; you want current packages |
| `requirements-lock.txt` | Full `pip freeze`, every transitive pin | Reproducing the published results |
| `environment.yaml` | Conda snapshot with build strings and the CUDA-side packages | Reproducing on a fresh GPU machine |

Both snapshots come from an environment shared with other coursework, so they
carry packages this project never imports. They are kept unpruned so the
snapshot stays faithful. If conda is slow to resolve from mainland China, point
it at a mirror (`channel_alias: https://mirrors.aliyun.com/anaconda`) — the
`intel` channel the snapshot needs is mirrored there too.

</details>

### Get the dataset

```bash
curl -O http://cs231n.stanford.edu/tiny-imagenet-200.zip
unzip -q tiny-imagenet-200.zip
```

Unzip it in the repo root — `./tiny-imagenet-200` is where the trainer looks by
default. Point `--data-dir` elsewhere if you keep datasets in a shared location.
The zip can be deleted once unpacked.

### Run

```bash
# Train the FFT model, then evaluate it and write figures to ./runs/fft/
python -m fftsteg train --epochs 64 --batch-size 32

# Same architecture with the frequency branch removed
python -m fftsteg train --epochs 64 --batch-size 32 --no-fft
```

Each run writes `encoder.h5`, `decoder.h5`, `loss.png`, `panel.png`, `error_histogram.png` and `metrics.json` into `runs/fft/` or `runs/baseline/`, and prints a table like:

```
stage          SSIM   PSNR (dB)         MSE    px err
------------------------------------------------------
cover        <cover image vs. stego image>
secret       <secret image vs. recovered secret>
noise        <after additive Gaussian noise>
jpeg         <after JPEG re-compression>
rotate       <after a 45-degree rotation>
```

For a quick sanity check that does not need the dataset, print the network topology:

```bash
python -m fftsteg summary          # FFT variant
python -m fftsteg summary --no-fft # baseline
```

## Features

### One architecture, two variants

The encoder and decoder are built from a single repeated unit: parallel 3×3, 4×4 and 5×5 convolutions concatenated together, so each block sees several receptive-field sizes at once. `use_fft` switches the frequency branch on or off without duplicating a line of the model.

```python
from fftsteg.models import build_stego_model

encoder, decoder, joint = build_stego_model((64, 64, 3), use_fft=True, beta=1.0)
```

`beta` weights the secret-recovery term against cover imperceptibility in the joint loss `‖C−C′‖² + β‖S−S′‖²`.

### Adversarial training loop

Each batch takes two steps: the joint model updates the encoder against a *frozen* decoder, then the decoder is updated on its own against the encoder's current output. The decoder therefore chases a moving target instead of overfitting one snapshot of the encoder, and Gaussian noise plus alpha-dropout on its input stop it from memorising exact pixel values.

```python
from fftsteg.train import train

history = train(encoder, decoder, joint, secret, cover, imaginary, epochs=64)
```

### Robustness evaluation built in

`fftsteg.evaluate` scores cover fidelity and secret recovery -- including the per-pixel error on a 0-255 scale that the deep-steganography literature usually quotes -- then replays the stego images through three channel distortions — Gaussian noise, JPEG re-compression, and a 45° rotation — and re-decodes each one. The rotation case rotates the reference secret too, so the metric measures damage to the payload rather than the rotation itself.

```python
from fftsteg.evaluate import evaluate, format_report

report, images = evaluate(encoder, decoder, secret, cover, imaginary)
print(format_report(report))
```

### The classic baseline, without TensorFlow

`fftsteg.classic_watermark` implements the non-learned Fourier watermarking scheme the thesis compares against: scatter the watermark over the cover's spectrum under a size-seeded permutation, add it at strength `alpha`, and subtract the two spectra to get it back. It depends only on NumPy, so it imports without pulling in TensorFlow.

```python
from fftsteg.classic_watermark import FourierWatermark

scheme = FourierWatermark(alpha=15.0)
stego = scheme.embed(cover, watermark)
recovered = scheme.extract(cover, stego)   # non-blind: needs the original
```

That "needs the original" is the whole point of the comparison — the learned decoder needs only the stego image.

### Tests

```bash
pytest
```

The suite covers the metrics and the classic watermark round-trip on NumPy alone, so it runs in under a second and needs no GPU.

## Known quirks

Kept honest rather than quietly patched, because some of them affect whether the published numbers can be reproduced.

- **`fft2d` transforms the wrong axes.** `tf.signal.fft2d` operates on the last two axes of its input. With NHWC tensors those are *width and channel*, not height and width — so the "2-D spectrum" the network sees is not the image spectrum a signal-processing reader would expect. This is inherited from the original implementation and is **preserved deliberately**: changing it changes the model, and the results above were measured with it in place. Treat it as a documented property of this architecture, not as a claim about 2-D image spectra.
- **The 2022 metric aggregation was buggy.** Robustness metrics were accumulated into variables that were reused across stages and divided by the wrong counts, so the printed noise/JPEG/rotation numbers in the thesis output cannot be trusted. `fftsteg.metrics.score_pairs` computes each stage independently. Only the cover-fidelity figures quoted above survived unchanged from the original evaluation.
- **The test split was scaled by `/2.` instead of `/255.`** in some of the original scripts. It never affected training — the test set was not used — but it is fixed here.
- **PSNR was computed wrongly, and two different wrong ways.** Some scripts used
  `20·log₁₀(MAX/√MSE)`, others `10·log₁₀(MAX/MSE)` — and the latter is missing the
  square on `MAX` that the definition requires. Worse, both passed `MAX = 255`
  while operating on images already scaled to `[0, 1]`. The net effect on the
  scripts that produced the published figures is a constant `10·log₁₀(255) =
  24.07 dB` inflation of every value. The [Results](#results) table above is
  corrected for this; the raw thesis output is not. `fftsteg.metrics.psnr` uses
  `10·log₁₀(MAX²/MSE)` with `max_value` defaulting to 1.0, matching the data scale.
- **MSE was summed over three channels but divided by two dimensions.** The
  original helper divided by `H×W` rather than `H×W×C`, so every reported MSE is
  three times the true mean. Corrected in the table above and in
  `fftsteg.metrics.mse`.
- **Watermark extraction had a sign error.** The classic baseline computed `original − watermarked`, so every recovered value clipped to zero on write. Fixed to `watermarked − original`.
- **Weights are not published.** Only the training code and figures survived; there are no checkpoints to download.

## Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

The most useful things anyone could add: a proper steganalysis evaluation (this was never tested against a trained detector), an axis-corrected FFT variant benchmarked against the original as a fair ablation, and published checkpoints so the results can be checked without a GPU.

If you're planning a larger change, please open an issue first to discuss what you'd like to change.

## License

[MIT](./LICENSE) © ryrenz
