"""Noise layers exposed by the public release.

The research distortion pipeline is intentionally not part of this repository.
Identity is the only supported layer and is the default for training and evaluation.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class Identity(nn.Module):
    """Return the encoded image without applying a distortion."""

    def forward(self, image_and_cover: torch.Tensor | Sequence[torch.Tensor]) -> torch.Tensor:
        if isinstance(image_and_cover, torch.Tensor):
            return image_and_cover
        if len(image_and_cover) != 2:
            raise ValueError("Identity expects [encoded_image, cover_image].")
        encoded_image, _ = image_and_cover
        return encoded_image


class NoisePipeline(nn.Module):
    """Validated public noise pipeline containing only :class:`Identity`."""

    def __init__(self, name: str = "identity") -> None:
        super().__init__()
        normalized = name.strip().lower()
        if normalized not in {"identity", "identity()"}:
            raise ValueError(
                f"Unsupported noise layer {name!r}. This release only provides 'identity'."
            )
        self.noise = Identity()

    def forward(self, image_and_cover: Sequence[torch.Tensor]) -> torch.Tensor:
        return self.noise(image_and_cover)
