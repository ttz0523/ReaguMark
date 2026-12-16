"""Distortion selection for both training and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from .screen_camera import ScreenShootingAdianAdder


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
    """Select a layer by name or by a JSON object with a name and layer options."""

    def __init__(self, name: str | dict[str, Any] = "identity") -> None:
        super().__init__()
        options = dict(name) if isinstance(name, dict) else {"name": name}
        layer = options.pop("name", None)
        if not isinstance(layer, str):
            raise TypeError("Noise configuration requires a string 'name'.")
        normalized = layer.strip().lower()
        if normalized in {"identity", "identity()"}:
            if options:
                raise ValueError("Identity takes no noise options.")
            self.name = "identity"
            self.noise = Identity()
        elif normalized == "screen_camera":
            self.name = "screen_camera"
            self.noise = ScreenShootingAdianAdder(**options)
        else:
            raise ValueError(f"Unknown noise layer {layer!r}. Use 'identity' or 'screen_camera'.")

    def forward(self, image_and_cover: torch.Tensor | Sequence[torch.Tensor]) -> torch.Tensor:
        return self.noise(image_and_cover)
