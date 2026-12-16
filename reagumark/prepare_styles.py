"""Precompute luminance statistics for the screen-camera layer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from .data import list_images
from .screen_camera import style_moments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pattern", default="*", help="For paired UHDM folders use '*_moire.jpg'.")
    parser.add_argument("--limit", type=int, help="Use only the first N sorted images.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive number.")
    paths = [p for p in list_images(args.directory) if p.match(args.pattern)][: args.limit]
    if not paths:
        parser.error("No style images matched.")
    if args.output.suffix.lower() != ".json":
        parser.error("Output must be a .json file.")
    rows = []
    for path in tqdm(paths, desc="style statistics"):
        mean, std = style_moments(path, torch.device("cpu"))
        rows.append([mean.item(), std.item()])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(rows, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
