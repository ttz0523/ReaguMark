"""Rebuild only the eight synthetic RGB texture fixtures in this directory."""

from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    output = Path(__file__).resolve().parent / "moire"
    output.mkdir(exist_ok=True)
    y, x = np.mgrid[-1:1:384j, -1:1:384j]
    for i, cycles in enumerate((8, 13, 19, 27, 38, 51, 67, 83)):
        angle = i * np.pi / 8
        u = x * np.cos(angle) + y * np.sin(angle)
        v = y * np.cos(angle) - x * np.sin(angle)
        phase = np.pi * cycles * (u + 0.12 * v**2 + 0.06 * u * v)
        beat = np.cos(phase * 0.96 + v * (i + 2))
        base = 0.61 + 0.11 * np.cos(phase) + 0.08 * beat
        rgb = np.stack(
            [base + 0.1 * np.sin(phase + offset) for offset in (0, 2 * np.pi / 3, 4 * np.pi / 3)],
            axis=-1,
        )
        Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(output / f"pattern_{i:02d}.png")


if __name__ == "__main__":
    main()
