"""Compact EDSR feature encoder used by the LIIF module."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn


def default_conv(
    in_channels: int, out_channels: int, kernel_size: int, bias: bool = True
) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=bias
    )


class MeanShift(nn.Conv2d):
    def __init__(
        self,
        rgb_range: float,
        rgb_mean: tuple[float, float, float] = (0.4488, 0.4371, 0.4040),
        rgb_std: tuple[float, float, float] = (1.0, 1.0, 1.0),
        sign: int = -1,
    ) -> None:
        super().__init__(3, 3, kernel_size=1)
        standard_deviation = torch.tensor(rgb_std)
        self.weight.data = torch.eye(3).reshape(3, 3, 1, 1) / standard_deviation.reshape(3, 1, 1, 1)
        self.bias.data = sign * rgb_range * torch.tensor(rgb_mean) / standard_deviation
        for parameter in self.parameters():
            parameter.requires_grad = False


class ResBlock(nn.Module):
    def __init__(self, channels: int, res_scale: float = 1.0) -> None:
        super().__init__()
        self.body = nn.Sequential(
            default_conv(channels, channels, 3),
            nn.ReLU(True),
            default_conv(channels, channels, 3),
        )
        self.res_scale = res_scale

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + self.body(tensor).mul(self.res_scale)


class EDSR(nn.Module):
    def __init__(self, n_resblocks: int = 16, n_feats: int = 64, res_scale: float = 1.0) -> None:
        super().__init__()
        self.args = SimpleNamespace(no_upsampling=True)
        self.sub_mean = MeanShift(1.0)
        self.add_mean = MeanShift(1.0, sign=1)
        self.head = nn.Sequential(default_conv(3, n_feats, 3))
        body = [ResBlock(n_feats, res_scale) for _ in range(n_resblocks)]
        body.append(default_conv(n_feats, n_feats, 3))
        self.body = nn.Sequential(*body)
        self.out_dim = n_feats

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        features = self.head(tensor)
        return features + self.body(features)
