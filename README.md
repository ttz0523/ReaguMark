# ReaguMark

[中文说明](README.zh-CN.md) · [Checkpoints](PRETRAINED.md) · [Mini dataset](datasets_mini/README.md)

Official implementation of **ReaguMark: A Resolution-Agnostic Unified Watermarking Framework for
Screen-Camera Distortion Resistance** (IEEE Transactions on Multimedia, 2026).

The repository includes the trained 30-bit model, the differentiable screen-camera layer,
and a small dataset. The quick start runs on CPU or CUDA. Once the dependencies are installed,
it uses only files in this repository.

## Quick start

Use Python 3.9 or newer in a virtual environment. From a terminal, run

```bash
git clone https://github.com/ttz0523/ReaguMark.git
cd ReaguMark
python -m pip install -e .
python evaluate.py
python train.py
```

You can also extract the [source ZIP](https://github.com/ttz0523/ReaguMark/archive/refs/heads/main.zip)
and run the last three commands from the extracted directory. Use `--device cpu` to force CPU
execution. For CUDA, install a compatible PyTorch and torchvision build first.

| Command | Default configuration | Result |
| --- | --- | --- |
| `python evaluate.py` | [evaluate_mini.json](configs/evaluate_mini.json) | Embed, simulate capture, and decode two test images with `pretrained/EC.pth` |
| `python train.py` | [train_mini.json](configs/train_mini.json) | Fine-tune the released model for one epoch on four images and validate on two |
| `python -m unittest discover -s tests -v` | [Tests](tests/) | Check the weights, distortion, reference statistics, and decoder-to-encoder gradients |

Evaluation writes `outputs/evaluation_mini/{watermarked,noised}`, `metrics.csv` and `summary.json`.
PSNR and SSIM compare the cover and watermarked image before distortion. The bit error rate
(`message_error_rate`) measures decoding **after** distortion. The decoder receives floating-point
tensors. Saved PNGs are clipped and quantized for viewing.

Training writes a separate `outputs/screen_camera_<timestamp>/` directory with configuration,
metrics, previews (cover, watermarked, simulated capture), and `checkpoints/{EC,D}.pth`.
The mini run uses batch size 1, scales from 1× to 1.25× and disables LPIPS to avoid a separate
AlexNet download. Its metrics are for checking the workflow. The paper's experiments use larger
datasets and a full training schedule.

## Screen-camera layer

[ScreenShootingAdianAdder](reagumark/screen_camera.py) runs between the implicit upsampler
and the decoder. It resizes the watermarked image to a square using its shorter side, perturbs
the four corners, applies luminance AdaIN, blends a sampled moiré texture, adds Gaussian noise,
and restores the original height and width. Gradients propagate through the distorted image.

| Parameter | Released model setting |
| --- | --- |
| Corner displacement | ±2 pixels |
| Reference Y mean / standard deviation factors | [0.95, 1.05] / [0.98, 1.02] |
| Multiply / grain-merge opacity | 0.125 / 0.1 |
| Multiply branch weight | Uniform in [0.65, 0.75] |
| Gaussian variance in the [−1, 1] domain | 0.001 |

To use the layer on a batch of RGB tensors in [0, 1] from the repository root, run

```python
import torch
from reagumark.noise import NoisePipeline

encoded = torch.rand(2, 3, 128, 192, requires_grad=True)
captured = NoisePipeline("screen_camera")(encoded)
captured.square().mean().backward()
```

## Use your own data

Paths in JSON configurations are relative to the working directory. Run commands from the
repository root. Provide RGB images in the following folders (grayscale inputs are converted to RGB).

```text
datasets/reagumark/
├── train/         # cover images
├── validation/    # held-out covers
├── test/          # evaluation images
├── styles/        # screen-camera reference photographs for Y statistics
└── moire/         # moiré texture images
```

For the full training configuration, run

```bash
python train.py --config configs/train_screen_camera.json
```

The [training configuration](configs/train_screen_camera.json) uses 128 × 128 base images,
30 bits, 1×–2× scaling, batch size 4, 150 epochs and LPIPS. The first LPIPS run may download
AlexNet weights. A CUDA GPU is recommended. `--data-root` overrides the location of the
training and validation covers. Set the two noise sources independently under `model.noise`
for training or `noise` for evaluation.

```json
{
  "name": "screen_camera",
  "style_source": "datasets/reagumark/styles",
  "moire_dir": "datasets/reagumark/moire"
}
```

`style_source` accepts a directory of reference images or a JSON array of luminance statistics.
To cache statistics from [UHDM](https://github.com/CVMI-Lab/UHDM) training images, run

```bash
python -m reagumark.prepare_styles path/to/UHDM/train datasets/reagumark/styles.json --pattern "*_moire.jpg"
```

Set `style_source` to `datasets/reagumark/styles.json` to use the cache. Use a folder containing
only texture images for `moire_dir`. The [mini dataset](datasets_mini/README.md) provides 16
reference statistic pairs and eight synthetic textures for the same layer.

To evaluate your images with the bundled noise inputs, run

```bash
python evaluate.py --input path/to/images --output outputs/my_evaluation
```

Pass `--checkpoint path/to/EC.pth` to evaluate a training run. Reduce `query_chunk_size` in
the evaluation JSON for limited GPU memory. The original clean-channel commands remain available.

```bash
python evaluate.py --config configs/evaluate_pretrained.json --input path/to/images
python train.py --config configs/train_identity.json --data-root path/to/dataset
```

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

## Rights and acknowledgments

See [sample provenance](datasets_mini/README.md) for the image credits and the
[UniDemoiré project](https://github.com/4DVLab/UniDemoire) for the moiré blending approach.
This repository does not include a software license. All rights remain with their respective
copyright holders unless separately specified.
