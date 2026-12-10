"""Project checkpoint P1: your photos as tensors.

The photos stay on your computer (data/ is in .gitignore), one folder per
category, named exactly as in categories.txt:

    project/data/raw/<category>/*.jpg
"""

from pathlib import Path

import numpy as np  # noqa: F401
import torch
from PIL import Image, ImageOps  # noqa: F401

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def read_categories(path: str | Path = "project/categories.txt") -> list[str]:
    """The category names: the file's lines without spaces at the ends, skipping
    empty lines and lines that start with #. ValueError unless there are 3 to 5
    names and no name repeats.
    """
    raise NotImplementedError


def load_image(path: str | Path, size: int = 32) -> torch.Tensor:
    """One photo as a float32 tensor (3, size, size) with values 0…1.

    Turned upright by its EXIF orientation (ImageOps.exif_transpose: phones
    store photos sideways), converted to RGB, cropped to a centred square and
    resized (ImageOps.fit).
    """
    raise NotImplementedError


def load_images(
    root: str | Path, categories: list[str], size: int = 32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every image in root/<category>/ for the categories in their given order.

    An image is a file whose suffix (any case) is in IMAGE_SUFFIXES; files are
    taken in name order. Returns x (N, 3, size, size) float32 and y (N,) int64,
    y = the category's index. ValueError when a category's folder is missing or
    has no images.
    """
    raise NotImplementedError


def split(
    x: torch.Tensor, y: torch.Tensor, test_fraction: float = 0.2, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(train_x, train_y, test_x, test_y), stratified and repeatable.

    From every class, round(n * test_fraction) examples (at least 1) go to the
    test part, chosen by torch.randperm with torch.Generator().manual_seed(seed);
    the rest is for training. Both parts keep the original order.
    """
    raise NotImplementedError
