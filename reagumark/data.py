"""Image datasets for variable-scale training, validation, and evaluation."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(path: str | Path) -> list[Path]:
    directory = Path(path)
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    images = sorted(item for item in directory.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No supported images found in: {directory}")
    return images


def _open_rgb(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, UnidentifiedImageError) as error:
        raise RuntimeError(f"Unable to read image: {path}") from error


class VariableScaleTrainDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, path: str | Path, low_height: int, low_width: int, max_scale: float):
        self.images = list_images(path)
        self.low_height = low_height
        self.low_width = low_width
        self.max_height = round(low_height * max_scale)
        self.max_width = round(low_width * max_scale)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index_and_scale: int | tuple[int, float]):
        if isinstance(index_and_scale, tuple):
            index, scale = index_and_scale
        else:
            index, scale = index_and_scale, 1.0
        image = _open_rgb(self.images[int(index)])
        high_height = round(self.low_height * scale)
        high_width = round(self.low_width * scale)

        resize_height = max(image.height, high_height, self.max_height)
        resize_width = max(image.width, high_width, self.max_width)
        if (resize_height, resize_width) != (image.height, image.width):
            image = TF.resize(image, [resize_height, resize_width], InterpolationMode.BICUBIC)

        top = random.randint(0, image.height - high_height)
        left = random.randint(0, image.width - high_width)
        high = TF.to_tensor(TF.crop(image, top, left, high_height, high_width))
        low = TF.resize(high, [self.low_height, self.low_width], InterpolationMode.BICUBIC)
        return low, high


class SameScaleBatchSampler(Sampler[list[tuple[int, float]]]):
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        scale_min: float,
        scale_max: float,
        *,
        shuffle: bool = True,
        drop_last: bool = True,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self) -> Iterator[list[tuple[int, float]]]:
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            batch = indices[start : start + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                continue
            scale = random.uniform(self.scale_min, self.scale_max)
            yield [(index, scale) for index in batch]

    def __len__(self) -> int:
        length, remainder = divmod(len(self.dataset), self.batch_size)
        return length if self.drop_last or not remainder else length + 1


class ValidationDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        path: str | Path,
        low_height: int,
        low_width: int,
        high_height: int,
        high_width: int,
    ) -> None:
        self.images = list_images(path)
        self.low_size = [low_height, low_width]
        self.high_size = [high_height, high_width]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = _open_rgb(self.images[index])
        high = TF.to_tensor(TF.resize(image, self.high_size, InterpolationMode.BICUBIC))
        low = TF.resize(high, self.low_size, InterpolationMode.BICUBIC)
        return low, high
