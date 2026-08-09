# ReaguMark

ReaguMark is a resolution-agnostic image watermark training, validation, and evaluation framework.
This public release contains the core model, reproducible command-line workflows, and one curated
pair of pretrained checkpoints.

## Publication

**ReaguMark: A Resolution-Agnostic Unified Watermarking Framework for Screen-Camera Distortion
Resistance**<br>
Yufeng Wu, Xin Liao, Baowei Wang, Han Fang, and Guiling Wang<br>
*IEEE Transactions on Multimedia*, 2026

```bibtex
@article{wu2026reagumark,
  author  = {Yufeng Wu and Xin Liao and Baowei Wang and Han Fang and Guiling Wang},
  title   = {ReaguMark: A Resolution-Agnostic Unified Watermarking Framework for Screen-Camera Distortion Resistance},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026}
}
```

GitHub also exposes the same metadata through [CITATION.cff](CITATION.cff).

## Release scope

- End-to-end training and validation with variable output scales.
- Pretrained encoder/LIIF/decoder and discriminator weights.
- Resolution-agnostic evaluation with memory-bounded LIIF queries.
- No datasets, generated results, experiment logs, cross-device photographs, or private distortion
  implementation.

## Installation

Python 3.9 or newer is required. A CUDA-capable GPU is strongly recommended for training and
high-resolution evaluation.

```bash
git clone https://github.com/ttz0523/ReaguMark.git
cd ReaguMark
python -m venv .venv
# Activate the environment for your operating system, then install:
python -m pip install --upgrade pip
python -m pip install -e .
```

Install a PyTorch build matching your CUDA runtime when the generic package selected by `pip` is not
appropriate for your machine.

## Data layout

Point `data.root` in `configs/train_identity.json` to a directory with the following layout:

```text
datasets/reagumark/
├── train/
│   ├── image_0001.jpg
│   └── ...
├── validation/
│   ├── image_0001.jpg
│   └── ...
└── test/
    ├── image_0001.jpg
    └── ...
```

Images may be PNG, JPEG, BMP, TIFF, or WebP. Training samples a shared random scale for each batch;
validation uses the configured fixed resolution.

## Training and validation

The checked-in configuration uses a 128 × 128 base image, 30-bit messages, and scales from 1× to 2×.

```bash
python train.py --config configs/train_identity.json
```

Useful overrides:

```bash
python train.py \
  --config configs/train_identity.json \
  --data-root /path/to/dataset \
  --output-dir outputs \
  --device cuda:0
```

Each run receives a new timestamped directory containing the resolved configuration, CSV metrics,
preview images, and the latest `EC.pth` and `D.pth`. To continue from the released weights, set
`training.resume_encoder_decoder` and `training.resume_discriminator` to the files under
`pretrained/`.

## Pretrained evaluation

Place test images in a directory and run:

```bash
python evaluate.py \
  --config configs/evaluate_pretrained.json \
  --input /path/to/test/images \
  --output outputs/evaluation
```

The command writes watermarked PNG files, per-image metrics, and an aggregate summary. Reduce
`query_chunk_size` in the evaluation configuration if GPU memory is limited.

## Checkpoints

`pretrained/EC.pth` contains the encoder, implicit upsampler, and decoder. `pretrained/D.pth` contains
the discriminator used by the training framework. The checkpoints are strictly validated by the
test suite. File sizes and SHA-256 checksums are recorded in [PRETRAINED.md](PRETRAINED.md).

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests verify the public distortion interface and ensure that both released checkpoints load with
exact key and tensor-shape matching.

## Repository structure

```text
configs/              Reproducible JSON configurations
pretrained/           Curated EC and discriminator checkpoints
reagumark/data.py     Training and validation datasets
reagumark/models/     Encoder, LIIF, decoder, and discriminator
reagumark/noise.py    Minimal public distortion interface
reagumark/training.py Training and validation engine
reagumark/evaluation.py Pretrained evaluation workflow
tests/                Compatibility and scope tests
```

## Notes

- Dataset and output directories are ignored by Git to prevent accidental publication.
- This repository does not include a software license. All rights remain with the copyright owner
  unless a license is added explicitly.
