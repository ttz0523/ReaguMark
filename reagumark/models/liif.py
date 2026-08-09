"""Local implicit image function for resolution-agnostic watermark residuals."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .edsr import EDSR


def make_coord(
    shape: tuple[int, int],
    *,
    flatten: bool = True,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    sequences = []
    for length in shape:
        radius = 1.0 / length
        sequences.append(
            -1.0 + radius + (2.0 * radius) * torch.arange(length, device=device, dtype=dtype)
        )
    coordinates = torch.stack(torch.meshgrid(*sequences, indexing="ij"), dim=-1)
    return coordinates.reshape(-1, coordinates.shape[-1]) if flatten else coordinates


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_list: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = in_dim
        for hidden_dim in hidden_list:
            layers.extend([nn.Linear(last_dim, hidden_dim), nn.ReLU()])
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, out_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        shape = tensor.shape[:-1]
        tensor = self.layers(tensor.reshape(-1, tensor.shape[-1]))
        return tensor.reshape(*shape, -1)


class LIIF(nn.Module):
    def __init__(
        self, local_ensemble: bool = True, feat_unfold: bool = True, cell_decode: bool = True
    ) -> None:
        super().__init__()
        self.local_ensemble = local_ensemble
        self.feat_unfold = feat_unfold
        self.cell_decode = cell_decode
        self.L = 4
        self.position = True
        self.encoder = EDSR()

        input_dim = self.encoder.out_dim * (9 if feat_unfold else 1)
        input_dim += 2
        if self.position:
            input_dim += 4 * self.L
        if self.cell_decode:
            input_dim += 2
        self.in_dim = input_dim
        self.out_dim = 3
        self.hidden_list = [256, 256, 256, 256]
        self.imnet = MLP(self.in_dim, self.out_dim, self.hidden_list)
        self.feat: torch.Tensor | None = None

    def gen_feat(self, image: torch.Tensor) -> torch.Tensor:
        self.feat = self.encoder(image)
        return self.feat

    def positional_encoding(self, coordinates: torch.Tensor) -> torch.Tensor:
        frequencies = 2 ** torch.arange(
            self.L, device=coordinates.device, dtype=coordinates.dtype
        ) * math.pi
        spectrum = coordinates[..., None] * frequencies
        encoded = torch.stack([spectrum.sin(), spectrum.cos()], dim=-2)
        return encoded.reshape(*coordinates.shape[:-1], -1)

    def query_rgb(self, coord: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        if self.feat is None:
            raise RuntimeError("Call gen_feat before query_rgb.")
        features = self.feat
        if self.feat_unfold:
            features = F.unfold(features, 3, padding=1).reshape(
                features.shape[0], features.shape[1] * 9, features.shape[2], features.shape[3]
            )

        offsets = [-1, 1] if self.local_ensemble else [0]
        epsilon = 1e-6 if self.local_ensemble else 0.0
        radius_height = 1.0 / features.shape[-2]
        radius_width = 1.0 / features.shape[-1]
        feature_coord = (
            make_coord(
                features.shape[-2:],
                flatten=False,
                device=features.device,
                dtype=features.dtype,
            )
            .permute(2, 0, 1)
            .unsqueeze(0)
            .expand(features.shape[0], 2, *features.shape[-2:])
        )

        predictions: list[torch.Tensor] = []
        areas: list[torch.Tensor] = []
        for offset_height in offsets:
            for offset_width in offsets:
                shifted = coord.clone()
                shifted[:, :, 0] += offset_height * radius_height + epsilon
                shifted[:, :, 1] += offset_width * radius_width + epsilon
                shifted.clamp_(-1 + 1e-6, 1 - 1e-6)

                queried_features = F.grid_sample(
                    features, shifted.flip(-1).unsqueeze(1), mode="nearest", align_corners=False
                )[:, :, 0, :].permute(0, 2, 1)
                queried_coord = F.grid_sample(
                    feature_coord,
                    shifted.flip(-1).unsqueeze(1),
                    mode="nearest",
                    align_corners=False,
                )[:, :, 0, :].permute(0, 2, 1)

                relative_coord = coord - queried_coord
                relative_coord[:, :, 0] *= features.shape[-2]
                relative_coord[:, :, 1] *= features.shape[-1]
                inputs = [queried_features, relative_coord]
                if self.position:
                    inputs.append(self.positional_encoding(relative_coord))
                if self.cell_decode:
                    relative_cell = cell.clone()
                    relative_cell[:, :, 0] *= features.shape[-2]
                    relative_cell[:, :, 1] *= features.shape[-1]
                    inputs.append(relative_cell)

                predictions.append(self.imnet(torch.cat(inputs, dim=-1)))
                areas.append(relative_coord[:, :, 0].abs() * relative_coord[:, :, 1].abs() + 1e-9)

        total_area = torch.stack(areas).sum(dim=0)
        if self.local_ensemble:
            areas[0], areas[3] = areas[3], areas[0]
            areas[1], areas[2] = areas[2], areas[1]
        result = torch.zeros_like(predictions[0])
        for prediction, area in zip(predictions, areas):
            result = result + prediction * (area / total_area).unsqueeze(-1)
        return result

    def forward(self, image: torch.Tensor, coord: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        self.gen_feat(image)
        return self.query_rgb(coord, cell)


class LIIFWrapper(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.liif = LIIF()

    @staticmethod
    def _queries(reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, height, width = reference.shape
        coordinates = make_coord(
            (height, width), device=reference.device, dtype=reference.dtype
        ).unsqueeze(0).expand(batch, -1, -1)
        cells = torch.ones_like(coordinates)
        # Preserve the cell layout used to train the released checkpoint. Changing
        # these two indexed rows to coordinate columns would invalidate its output.
        cells[:, 0] *= 2.0 / height
        cells[:, 1] *= 2.0 / width
        return coordinates, cells

    def forward(self, encoded_low: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = reference.shape
        coordinates, cells = self._queries(reference)
        residual = self.liif(encoded_low, coordinates, cells)
        return residual.permute(0, 2, 1).reshape(batch, channels, height, width) + reference

    def forward_batched(
        self, encoded_low: torch.Tensor, reference: torch.Tensor, chunk_size: int = 3000
    ) -> torch.Tensor:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        batch, channels, height, width = reference.shape
        coordinates, cells = self._queries(reference)
        self.liif.gen_feat(encoded_low)
        predictions = [
            self.liif.query_rgb(coordinates[:, start:end], cells[:, start:end])
            for start in range(0, coordinates.shape[1], chunk_size)
            for end in [min(start + chunk_size, coordinates.shape[1])]
        ]
        residual = torch.cat(predictions, dim=1)
        return residual.permute(0, 2, 1).reshape(batch, channels, height, width) + reference
