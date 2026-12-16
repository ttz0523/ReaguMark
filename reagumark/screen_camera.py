"""ReaguMark screen-camera distortion used by the released encoder-decoder."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import torch
from kornia.geometry.transform import get_perspective_transform, warp_perspective
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.functional import to_tensor

from .data import _open_rgb, list_images


def _perspective(image: torch.Tensor, distance: float) -> torch.Tensor:
    batch, _, side, _ = image.shape
    last = side - 1
    source = torch.tensor([[0, 0], [last, 0], [last, last], [0, last]], dtype=torch.float32).repeat(
        batch, 1, 1
    )
    target = torch.empty_like(source)
    for i in range(batch):
        # Preserve the training code's sampling order and its one-pixel difference
        # between the source (side - 1) and destination (side) corner coordinates.
        tl_x, tl_y, bl_x, bl_y, tr_x, tr_y, br_x, br_y = [
            random.uniform(-distance, distance) for _ in range(8)
        ]
        target[i] = torch.tensor(
            [[tl_x, tl_y], [tr_x + side, tr_y], [br_x + side, br_y + side], [bl_x, bl_y + side]]
        )
    matrix = get_perspective_transform(source, target).to(image)
    return warp_perspective(image, matrix, dsize=(side, side), align_corners=True)


def _luma(rgb: torch.Tensor) -> torch.Tensor:
    return 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


def _moments(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = y.flatten(2)
    mean = flat.mean(dim=2)
    std = (flat.var(dim=2, unbiased=False) + 1e-5).sqrt()
    return mean[..., None, None], std[..., None, None]


def style_moments(path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the two scalars the training layer uses from a reference photograph."""
    rgb = to_tensor(_open_rgb(path)).unsqueeze(0).to(device)
    return _moments(_luma(rgb))


def _read_styles(source: Path) -> list[Path] | list[tuple[float, float]]:
    if source.suffix.lower() != ".json":
        return list_images(source)
    with source.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a non-empty list of [mean, std] pairs in {source}")
    pairs = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"Invalid [mean, std] pair in {source}")
        mean, std = map(float, row)
        if not (0 <= mean <= 1 and math.isfinite(std) and std > 0):
            raise ValueError(f"Invalid luminance statistics in {source}")
        pairs.append((mean, std))
    return pairs


class LuminanceAdaIN(nn.Module):
    """Sample one style per batch and transform only Y, retaining the content U and V."""

    def __init__(self, style_source, mean_perturb_range, std_perturb_range):
        super().__init__()
        self.styles = _read_styles(Path(style_source))
        self.mean_range = mean_perturb_range
        self.std_range = std_perturb_range

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        style = random.choice(self.styles)
        if isinstance(style, Path):
            mean, std = style_moments(style, image.device)
        else:
            mean, std = image.new_tensor(style).unbind()
        mean = mean * random.uniform(*self.mean_range)
        std = std * random.uniform(*self.std_range)

        y = _luma(image)
        r, g, b = image.chunk(3, dim=1)
        u = -0.1687 * r - 0.3313 * g + 0.5 * b
        v = 0.5 * r - 0.4187 * g - 0.0813 * b
        content_mean, content_std = _moments(y)
        y = (y - content_mean) / content_std * std + mean
        return torch.cat(
            [y + 1.40198758 * v, y - 0.344113281 * u - 0.714103821 * v, y + 1.77197812 * u],
            dim=1,
        )


class MoireAdder(nn.Module):
    """Sample and blend a separately cropped texture for each square image."""

    def __init__(self, moire_dir, multiply_opacity, grain_merge_opacity):
        super().__init__()
        self.paths = list_images(moire_dir)
        self.multiply_opacity = multiply_opacity
        self.grain_merge_opacity = grain_merge_opacity

    def _sample(self, image: torch.Tensor) -> torch.Tensor:
        texture = to_tensor(_open_rgb(random.choice(self.paths))).to(image)
        height, width = texture.shape[-2:]
        mode = random.randint(0, 3)
        if mode < 3:
            side = max(1, int(min(height, width) * (1.0, 0.75, 0.5)[mode]))
            top = random.randint(0, height - side) if height > side else 0
            left = random.randint(0, width - side) if width > side else 0
            texture = texture[:, top : top + side, left : left + side]
        return F.interpolate(
            texture[None], size=image.shape[-2:], mode="bilinear", align_corners=False
        )[0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        outputs = []
        for image in images:
            image = torch.where(image.amax() > 10, image / 255, image)
            texture = self._sample(image)
            # With fully opaque RGB inputs the alpha ratios equal the two opacities.
            a, b = self.multiply_opacity, self.grain_merge_opacity
            multiply = (texture * image).clamp(0, 1) * a + image * (1 - a)
            grain = (texture + image - 0.5).clamp(0, 1) * b + image * (1 - b)
            weight = image.new_tensor(random.uniform(0.65, 0.75))
            outputs.append(multiply * weight + grain * (1 - weight))
        return torch.stack(outputs)


class ScreenShootingAdianAdder(nn.Module):
    """Original layer name and the settings used for the released 30-bit checkpoint."""

    def __init__(
        self,
        distance: float = 2,
        mean_perturb_range: tuple[float, float] = (0.95, 1.05),
        std_perturb_range: tuple[float, float] = (0.98, 1.02),
        bl_method_1_op: float = 0.125,
        bl_method_2_op: float = 0.1,
        *,
        style_source: str | Path = "datasets_mini/style_stats.json",
        moire_dir: str | Path = "datasets_mini/moire",
    ):
        super().__init__()
        self.distance = distance
        self.adain_transfer = LuminanceAdaIN(style_source, mean_perturb_range, std_perturb_range)
        self.moire_transfer = MoireAdder(moire_dir, bl_method_1_op, bl_method_2_op)

    def forward(self, image_and_cover) -> torch.Tensor:
        image = image_and_cover if isinstance(image_and_cover, torch.Tensor) else image_and_cover[0]
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 2:
            raise ValueError("Expected RGB images of shape [B, 3, H, W] with H, W >= 2.")
        height, width = image.shape[-2:]
        side = min(height, width)
        square = F.interpolate(
            (image - 0.5) * 2, size=(side, side), mode="bilinear", align_corners=False
        )
        warped = _perspective(square, self.distance)
        lit = self.adain_transfer((warped + 1) / 2)
        blended = (self.moire_transfer(lit) - 0.5) * 2
        # The reference code draws on the CPU and adds variance 0.001 in [-1, 1].
        noisy = blended + math.sqrt(0.001) * torch.randn(blended.shape).to(blended)
        restored = F.interpolate(noisy, size=(height, width), mode="bilinear", align_corners=False)
        return (restored + 1) / 2
