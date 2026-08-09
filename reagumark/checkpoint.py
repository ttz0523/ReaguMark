"""Checkpoint utilities compatible with the released model files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def _state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("state_dict", "model", "encoder_decoder"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                payload = candidate
                break
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError("Checkpoint does not contain a valid state dictionary.")
    if payload and all(key.startswith("module.") for key in payload):
        payload = {key.removeprefix("module."): value for key, value in payload.items()}
    return payload


def load_weights(
    module: nn.Module,
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> None:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch < 2.0 compatibility.
        payload = torch.load(checkpoint_path, map_location=device)
    module.load_state_dict(_state_dict(payload), strict=strict)


def save_weights(module: nn.Module, path: str | Path) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(module.state_dict(), checkpoint_path)
