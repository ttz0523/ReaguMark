"""Core convolution and message-processing blocks."""

from __future__ import annotations

import math

import torch
from torch import nn


class ConvBNRelu(nn.Module):
    def __init__(self, channels_in: int, channels_out: int, stride: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, stride, padding=1),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.layers(tensor)


class ConvNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, blocks: int) -> None:
        super().__init__()
        layers = [ConvBNRelu(in_channels, out_channels)] if blocks else []
        layers.extend(ConvBNRelu(out_channels, out_channels) for _ in range(blocks - 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.layers(tensor)


def _find_message_grid(height: int, width: int, message_dim: int, channels: int) -> tuple[int, int]:
    candidates: list[tuple[int, int]] = []
    for grid_height in range(1, height + 1):
        height_ratio = height // grid_height if height % grid_height == 0 else 0
        if not height_ratio or height_ratio & (height_ratio - 1):
            continue
        for grid_width in range(1, width + 1):
            width_ratio = width // grid_width if width % grid_width == 0 else 0
            if not width_ratio or width_ratio & (width_ratio - 1):
                continue
            if height_ratio == width_ratio and grid_height * grid_width * channels >= message_dim:
                candidates.append((grid_height, grid_width))
    if not candidates:
        raise ValueError(
            "No valid message grid exists. Image dimensions must support equal power-of-two scaling."
        )
    return min(candidates, key=lambda pair: pair[0] * pair[1])


class MessageProcess(nn.Module):
    """Expand a bit vector into a spatial feature map."""

    def __init__(
        self,
        height: int,
        width: int,
        message_dim: int,
        in_channels: int = 1,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.message_dim = message_dim
        self.in_channels = in_channels
        self.h, self.w = _find_message_grid(height, width, message_dim, in_channels)
        self.expand_len = self.h * self.w * in_channels
        up_times = int(math.log2(height // self.h))

        layers: list[nn.Module] = []
        channels = in_channels
        if up_times == 0:
            layers.extend(
                [
                    nn.Conv2d(channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    ConvBNRelu(out_channels, out_channels),
                ]
            )
        else:
            for _ in range(up_times):
                layers.extend(
                    [
                        nn.ConvTranspose2d(channels, out_channels, kernel_size=2, stride=2),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True),
                        ConvBNRelu(out_channels, out_channels),
                    ]
                )
                channels = out_channels
        self.deconv = nn.Sequential(*layers)

    def forward(self, message: torch.Tensor) -> torch.Tensor:
        batch, message_dim = message.shape
        if message_dim != self.message_dim:
            raise ValueError(f"Expected {self.message_dim} message bits, received {message_dim}.")
        if message_dim < self.expand_len:
            repeat_times = math.ceil(self.expand_len / message_dim)
            message = message.repeat(1, repeat_times)[:, : self.expand_len]
        tensor = message.reshape(batch, self.in_channels, self.h, self.w)
        return self.deconv(tensor)


class DMessageProcess(nn.Module):
    """Reduce an image feature map back to a message vector."""

    def __init__(
        self,
        height: int,
        width: int,
        message_dim: int,
        in_channels: int = 1,
        out_channels: int = 1,
        mid_channels: int = 64,
    ) -> None:
        super().__init__()
        self.message_dim = message_dim
        grid_height, _ = _find_message_grid(height, width, message_dim, 1)
        down_times = int(math.log2(height // grid_height))

        layers: list[nn.Module] = []
        channels = in_channels
        if down_times == 0:
            layers.extend(
                [ConvBNRelu(channels, mid_channels), ConvBNRelu(mid_channels, out_channels)]
            )
        else:
            for _ in range(down_times):
                layers.extend(
                    [
                        nn.Conv2d(channels, mid_channels, kernel_size=2, stride=2),
                        nn.BatchNorm2d(mid_channels),
                        nn.ReLU(inplace=True),
                    ]
                )
                channels = mid_channels
            layers.append(ConvBNRelu(mid_channels, out_channels))
        self.pool = nn.Sequential(*layers)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        batch = feature_map.shape[0]
        flattened = self.pool(feature_map).reshape(batch, -1)
        if flattened.shape[1] < self.message_dim:
            raise RuntimeError("Decoded feature vector is shorter than the configured message.")
        return flattened[:, : self.message_dim]
