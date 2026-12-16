"""Evaluate the released encoder-decoder checkpoint with the configured distortion."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import kornia
import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from torchvision.utils import save_image
from tqdm import tqdm

from .checkpoint import load_weights
from .config import load_json
from .data import _open_rgb, list_images
from .metrics import message_error_rate, psnr
from .models import EncoderDecoder
from .training import resolve_device


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def run(config: dict[str, Any]) -> dict[str, float]:
    seed = int(config.get("seed", 42))
    _seed(seed)
    device = resolve_device(str(config.get("device", "auto")))
    image_height = int(config.get("image_height", 128))
    image_width = int(config.get("image_width", 128))
    message_length = int(config.get("message_length", 30))
    strength = float(config.get("strength", 1.0))
    chunk_size = int(config.get("query_chunk_size", 3000))
    input_path = Path(config["input"])
    output_path = Path(config.get("output", "outputs/evaluation"))
    output_images = output_path / "watermarked"
    output_images.mkdir(parents=True, exist_ok=True)

    model = EncoderDecoder(
        image_height, image_width, message_length, config.get("noise", "identity")
    ).to(device)
    load_weights(model, config["checkpoint"], device=device, strict=True)
    model.eval()
    print(f"Device: {device} | Noise: {model.noise.name}")
    output_noised = output_path / "noised"
    if model.noise.name != "identity":
        output_noised.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for image_path in tqdm(list_images(input_path), desc="evaluate"):
        high = TF.to_tensor(_open_rgb(image_path)).unsqueeze(0).to(device)
        low = TF.resize(
            high, [image_height, image_width], interpolation=InterpolationMode.BICUBIC
        )
        message = torch.randint(0, 2, (1, message_length), device=device).float()
        encoded_low = model.encoder(low, message)
        encoded_high = model.liif.forward_batched(encoded_low, high, chunk_size)
        watermarked = high + (encoded_high - high) * strength
        noised = model.noise([watermarked, high])
        decoded = model.decoder(noised)
        watermarked_for_metrics = watermarked.clamp(0, 1)
        ssim = 1.0 - 2.0 * kornia.losses.ssim_loss(
            watermarked_for_metrics, high, window_size=5, reduction="mean"
        )
        row = {
            "image": image_path.name,
            "message_error_rate": float(message_error_rate(message, decoded)),
            "psnr": float(psnr(watermarked_for_metrics, high)),
            "ssim": float(ssim),
        }
        rows.append(row)
        save_image(watermarked_for_metrics.squeeze(0).cpu(), output_images / f"{image_path.stem}.png")
        if model.noise.name != "identity":
            save_image(noised[0].clamp(0, 1).cpu(), output_noised / f"{image_path.stem}.png")

    summary = {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in ("message_error_rate", "psnr", "ssim")
    }
    summary["images"] = len(rows)
    with (output_path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (output_path / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the released ReaguMark checkpoint.")
    parser.add_argument("--config", default="configs/evaluate_mini.json")
    parser.add_argument("--input", help="Override the input image directory.")
    parser.add_argument("--output", help="Override the evaluation output directory.")
    parser.add_argument("--checkpoint", help="Override the encoder-decoder checkpoint.")
    parser.add_argument("--device", help="Override device (for example: auto, cpu, cuda, cuda:0).")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_json(args.config)
    for key in ("input", "output", "checkpoint", "device"):
        value = getattr(args, key)
        if value:
            config[key] = value
    run(config)
