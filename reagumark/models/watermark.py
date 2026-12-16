"""ReaguMark encoder, implicit upsampler, decoder, and discriminator."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from reagumark.noise import NoisePipeline

from .blocks import ConvBNRelu, ConvNet, DMessageProcess, MessageProcess
from .liif import LIIFWrapper


class Encoder(nn.Module):
    def __init__(
        self, image_height: int, image_width: int, message_length: int, blocks: int = 4, channels: int = 64
    ) -> None:
        super().__init__()
        self.message_pre_layer = nn.Sequential(
            MessageProcess(image_height, image_width, message_length, 1, channels),
            ConvNet(channels, channels, blocks=max(blocks, 1)),
            ConvBNRelu(channels, 3),
        )
        self.image_pre_layer = nn.Sequential(
            ConvBNRelu(3, channels), ConvBNRelu(channels, channels), ConvBNRelu(channels, 3)
        )
        self.final_conv = ConvBNRelu(6, 3)

    def forward(self, image: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        message_features = self.message_pre_layer(message)
        image_features = self.image_pre_layer(image)
        return self.final_conv(torch.cat([image_features, message_features], dim=1))


class Decoder(nn.Module):
    def __init__(
        self, image_height: int, image_width: int, message_length: int, channels: int = 64
    ) -> None:
        super().__init__()
        self.image_height = image_height
        self.image_width = image_width
        self.first_layers = nn.Sequential(
            DMessageProcess(image_height, image_width, message_length, 3, 1, channels)
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        resized = F.interpolate(
            image,
            size=(self.image_height, self.image_width),
            mode="bilinear",
            align_corners=False,
        )
        return self.first_layers(resized)


class EncoderDecoder(nn.Module):
    def __init__(
        self,
        image_height: int = 128,
        image_width: int = 128,
        message_length: int = 30,
        noise: str | dict[str, Any] = "identity",
    ) -> None:
        super().__init__()
        self.encoder = Encoder(image_height, image_width, message_length)
        self.noise = NoisePipeline(noise)
        self.liif = LIIFWrapper()
        self.decoder = Decoder(image_height, image_width, message_length)

    def forward(
        self,
        low_image: torch.Tensor,
        high_image: torch.Tensor,
        message: torch.Tensor,
        *,
        query_chunk_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded_low = self.encoder(low_image, message)
        if query_chunk_size is None:
            encoded_high = self.liif(encoded_low, high_image)
        else:
            encoded_high = self.liif.forward_batched(encoded_low, high_image, query_chunk_size)
        noised_high = self.noise([encoded_high, high_image])
        decoded_message = self.decoder(noised_high)
        return encoded_low, encoded_high, noised_high, decoded_message


class Discriminator(nn.Module):
    def __init__(self, blocks: int = 4, channels: int = 64) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            ConvNet(3, channels, blocks), nn.AdaptiveAvgPool2d(output_size=(1, 1))
        )
        self.linear = nn.Linear(channels, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.layers(image).flatten(1)
        return self.linear(features)
