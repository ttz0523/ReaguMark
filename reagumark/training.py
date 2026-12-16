"""Command-line training and validation loop."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import kornia
import numpy as np
import torch
import torch.nn.functional as F
from pytorch_msssim import MS_SSIM
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image
from tqdm import tqdm

from .checkpoint import load_weights, save_weights
from .config import load_json, require
from .data import SameScaleBatchSampler, ValidationDataset, VariableScaleTrainDataset
from .metrics import message_error_rate, psnr
from .models import Discriminator, EncoderDecoder


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA device was requested, but CUDA is unavailable.")
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LossComputer:
    def __init__(self, settings: dict[str, Any], device: torch.device) -> None:
        self.discriminator_weight = float(settings["discriminator_weight"])
        self.image_mse_weight = float(settings["image_mse_weight"])
        self.image_msssim_weight = float(settings["image_msssim_weight"])
        self.image_lpips_weight = float(settings["image_lpips_weight"])
        self.message_weight = float(settings["message_weight"])
        self.ms_ssim = MS_SSIM(data_range=1.0, size_average=True, channel=3, win_size=7).to(device)
        self.lpips: nn.Module | None = None
        if self.image_lpips_weight > 0:
            import lpips

            self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device)
            self.lpips.eval()
            for parameter in self.lpips.parameters():
                parameter.requires_grad_(False)

    def generator(
        self,
        low: torch.Tensor,
        high: torch.Tensor,
        encoded_low: torch.Tensor,
        encoded_high: torch.Tensor,
        message: torch.Tensor,
        decoded: torch.Tensor,
        discriminator_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        adversarial = F.binary_cross_entropy_with_logits(
            discriminator_logits, torch.ones_like(discriminator_logits)
        )
        low_mse = F.mse_loss(encoded_low, low)
        high_mse = F.mse_loss(encoded_high, high)
        high_msssim = 1.0 - self.ms_ssim(encoded_high, high)
        if self.lpips is None:
            high_lpips = high_mse.new_zeros(())
        else:
            high_lpips = self.lpips(encoded_high * 2.0 - 1.0, high * 2.0 - 1.0).mean()
        message_mse = F.mse_loss(decoded, message)
        total = (
            self.discriminator_weight * adversarial
            + self.image_mse_weight * high_mse
            + self.image_msssim_weight * high_msssim
            + self.image_lpips_weight * high_lpips
            + self.message_weight * message_mse
        )
        return total, {
            "g_loss": total,
            "g_adversarial": adversarial,
            "low_mse": low_mse,
            "high_mse": high_mse,
            "high_msssim": high_msssim,
            "high_lpips": high_lpips,
            "message_mse": message_mse,
        }


def _average(totals: dict[str, float], count: int) -> dict[str, float]:
    return {key: value / max(count, 1) for key, value in totals.items()}


def _append_csv(path: Path, epoch: int, values: dict[str, float]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", *values.keys()])
        if write_header:
            writer.writeheader()
        writer.writerow({"epoch": epoch, **values})


def _record(totals: dict[str, float], values: dict[str, torch.Tensor | float]) -> None:
    for key, value in values.items():
        totals[key] += float(value.detach().item() if isinstance(value, torch.Tensor) else value)


def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def _train_epoch(
    model: EncoderDecoder,
    discriminator: Discriminator,
    loader: DataLoader,
    generator_optimizer: AdamW,
    discriminator_optimizer: AdamW,
    losses: LossComputer,
    message_length: int,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    discriminator.train()
    totals: dict[str, float] = defaultdict(float)
    for low, high in tqdm(loader, desc="train", leave=False):
        low, high = low.to(device, non_blocking=True), high.to(device, non_blocking=True)
        message = torch.randint(0, 2, (low.shape[0], message_length), device=device).float()
        encoded_low, encoded_high, _, decoded = model(low, high, message)

        discriminator_optimizer.zero_grad(set_to_none=True)
        cover_logits = discriminator(high)
        encoded_logits = discriminator(encoded_high.detach())
        cover_loss = F.binary_cross_entropy_with_logits(cover_logits, torch.ones_like(cover_logits))
        encoded_loss = F.binary_cross_entropy_with_logits(encoded_logits, torch.zeros_like(encoded_logits))
        discriminator_loss = cover_loss + encoded_loss
        discriminator_loss.backward()
        discriminator_optimizer.step()

        _set_requires_grad(discriminator, False)
        generator_optimizer.zero_grad(set_to_none=True)
        generator_loss, generator_values = losses.generator(
            low,
            high,
            encoded_low,
            encoded_high,
            message,
            decoded,
            discriminator(encoded_high),
        )
        generator_loss.backward()
        generator_optimizer.step()
        _set_requires_grad(discriminator, True)

        ssim = 1.0 - 2.0 * kornia.losses.ssim_loss(
            encoded_high.detach(), high, window_size=5, reduction="mean"
        )
        _record(
            totals,
            {
                **generator_values,
                "d_loss": discriminator_loss,
                "message_error_rate": message_error_rate(message, decoded),
                "psnr": psnr(encoded_high.detach(), high),
                "ssim": ssim,
            },
        )
    return _average(totals, len(loader))


@torch.no_grad()
def _validate(
    model: EncoderDecoder,
    discriminator: Discriminator,
    loader: DataLoader,
    losses: LossComputer,
    message_length: int,
    device: torch.device,
    preview_path: Path,
    preview_images: int,
) -> dict[str, float]:
    model.eval()
    discriminator.eval()
    totals: dict[str, float] = defaultdict(float)
    previews: list[torch.Tensor] = []
    for low, high in tqdm(loader, desc="validation", leave=False):
        low, high = low.to(device, non_blocking=True), high.to(device, non_blocking=True)
        message = torch.randint(0, 2, (low.shape[0], message_length), device=device).float()
        encoded_low, encoded_high, noised_high, decoded = model(low, high, message)
        generator_loss, generator_values = losses.generator(
            low,
            high,
            encoded_low,
            encoded_high,
            message,
            decoded,
            discriminator(encoded_high),
        )
        cover_logits = discriminator(high)
        encoded_logits = discriminator(encoded_high)
        discriminator_loss = F.binary_cross_entropy_with_logits(
            cover_logits, torch.ones_like(cover_logits)
        ) + F.binary_cross_entropy_with_logits(encoded_logits, torch.zeros_like(encoded_logits))
        ssim = 1.0 - 2.0 * kornia.losses.ssim_loss(
            encoded_high, high, window_size=5, reduction="mean"
        )
        _record(
            totals,
            {
                **generator_values,
                "g_loss": generator_loss,
                "d_loss": discriminator_loss,
                "message_error_rate": message_error_rate(message, decoded),
                "psnr": psnr(encoded_high, high),
                "ssim": ssim,
            },
        )
        if len(previews) < preview_images:
            previews.append(torch.cat([high[:1], encoded_high[:1], noised_high[:1]], dim=0).cpu())

    if previews:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        save_image(torch.cat(previews, dim=0).clamp(0, 1), preview_path, nrow=3)
    return _average(totals, len(loader))


def _scheduler(optimizer: AdamW, epochs: int) -> SequentialLR:
    warmup_epochs = min(3, max(1, epochs - 1))
    warmup = LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-6)
    return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_epochs])


def run(config: dict[str, Any]) -> Path:
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(str(config.get("device", "auto")))
    data_config = require(config, "data", "config")
    model_config = require(config, "model", "config")
    training_config = require(config, "training", "config")

    data_root = Path(require(data_config, "root", "data"))
    train_path = data_root / str(data_config.get("train_subdir", "train"))
    validation_path = data_root / str(data_config.get("validation_subdir", "validation"))
    image_height = int(model_config["image_height"])
    image_width = int(model_config["image_width"])
    message_length = int(model_config["message_length"])
    batch_size = int(training_config["batch_size"])
    epochs = int(training_config["epochs"])

    train_dataset = VariableScaleTrainDataset(
        train_path, image_height, image_width, float(model_config["scale_max"])
    )
    sampler = SameScaleBatchSampler(
        train_dataset,
        batch_size,
        float(model_config["scale_min"]),
        float(model_config["scale_max"]),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=int(data_config.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
    )
    validation_dataset = ValidationDataset(
        validation_path,
        image_height,
        image_width,
        int(model_config["validation_height"]),
        int(model_config["validation_width"]),
    )
    validation_count = min(
        len(validation_dataset), int(training_config.get("validation_max_images", 10))
    )
    validation_loader = DataLoader(
        Subset(validation_dataset, range(validation_count)),
        batch_size=1,
        shuffle=False,
        num_workers=int(data_config.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
    )

    model = EncoderDecoder(
        image_height, image_width, message_length, model_config.get("noise", "identity")
    ).to(device)
    discriminator = Discriminator().to(device)
    resume_encoder_decoder = training_config.get("resume_encoder_decoder")
    resume_discriminator = training_config.get("resume_discriminator")
    if resume_encoder_decoder:
        load_weights(model, resume_encoder_decoder, device=device)
    if resume_discriminator:
        load_weights(discriminator, resume_discriminator, device=device)

    learning_rate = float(training_config["learning_rate"])
    generator_optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.02)
    discriminator_optimizer = AdamW(discriminator.parameters(), lr=learning_rate, weight_decay=0.02)
    generator_scheduler = _scheduler(generator_optimizer, epochs)
    discriminator_scheduler = _scheduler(discriminator_optimizer, epochs)
    losses = LossComputer(training_config, device)

    run_name = time.strftime(f"{model.noise.name}_%Y%m%d_%H%M%S")
    output = Path(training_config.get("output_dir", "outputs")) / run_name
    (output / "checkpoints").mkdir(parents=True, exist_ok=False)
    (output / "previews").mkdir()
    with (output / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=False)

    print(f"Device: {device}")
    print(f"Noise: {model.noise.name}")
    print(f"Run directory: {output}")
    for epoch in range(1, epochs + 1):
        train_values = _train_epoch(
            model,
            discriminator,
            train_loader,
            generator_optimizer,
            discriminator_optimizer,
            losses,
            message_length,
            device,
        )
        validation_values = _validate(
            model,
            discriminator,
            validation_loader,
            losses,
            message_length,
            device,
            output / "previews" / f"epoch_{epoch:04d}.png",
            int(training_config.get("preview_images", 4)),
        )
        generator_scheduler.step()
        discriminator_scheduler.step()
        _append_csv(output / "train.csv", epoch, train_values)
        _append_csv(output / "validation.csv", epoch, validation_values)
        save_weights(model, output / "checkpoints" / "EC.pth")
        save_weights(discriminator, output / "checkpoints" / "D.pth")
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"train BER {train_values['message_error_rate']:.4f} | "
            f"val BER {validation_values['message_error_rate']:.4f} | "
            f"val PSNR {validation_values['psnr']:.2f} dB"
        )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train ReaguMark and validate decoded messages.")
    parser.add_argument("--config", default="configs/train_mini.json")
    parser.add_argument("--data-root", help="Override data.root from the JSON configuration.")
    parser.add_argument("--output-dir", help="Override training.output_dir.")
    parser.add_argument("--device", help="Override device (for example: auto, cpu, cuda, cuda:0).")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_json(args.config)
    if args.data_root:
        config["data"]["root"] = args.data_root
    if args.output_dir:
        config["training"]["output_dir"] = args.output_dir
    if args.device:
        config["device"] = args.device
    run(config)
