"""Metrics shared by training and evaluation."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def message_error_rate(message: torch.Tensor, decoded: torch.Tensor) -> torch.Tensor:
    expected = message >= 0.5
    predicted = decoded >= 0.5
    return (expected != predicted).float().mean()


def psnr(prediction: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    mse = F.mse_loss(prediction, target)
    if mse <= torch.finfo(mse.dtype).eps:
        return prediction.new_tensor(100.0)
    return 10.0 * torch.log10(prediction.new_tensor(data_range**2) / mse)
