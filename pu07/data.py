"""PU07: data — a folder Dataset, normalization, augmentation and unequal classes.

    python -m pytest pu07

Until a function is written it raises NotImplementedError and its tests fail.
"""

from pathlib import Path

import torch
from PIL import Image, ImageOps  # noqa: F401
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class FolderDataset(Dataset):
    """root/<class>/<picture>: the classes are root's subfolders in name order, the
    pictures the files whose suffix (any case) is in IMAGE_SUFFIXES, in name order.

    self.classes: the class names; self.targets: every example's class (ints).
    __getitem__(i) -> (picture, class): the picture opened, turned upright by its
    EXIF tag (ImageOps.exif_transpose), converted to `mode`, then `transform`
    (transforms.ToTensor() when transform is None).
    """

    def __init__(self, root: str | Path, transform=None, mode: str = "RGB"):
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        raise NotImplementedError


def mean_std(dataset: Dataset) -> tuple[torch.Tensor, torch.Tensor]:
    """The mean and the standard deviation of every channel over all pictures of the
    dataset (its items are (tensor (C, H, W), class)): two tensors of shape (C,)."""
    raise NotImplementedError


def train_transform(size: int, mean, std) -> transforms.Compose:
    """RandomResizedCrop(size, scale=(0.8, 1.0)), RandomHorizontalFlip(), ToTensor(),
    Normalize(mean, std)."""
    raise NotImplementedError


def eval_transform(size: int, mean, std) -> transforms.Compose:
    """Resize(size), CenterCrop(size), ToTensor(), Normalize(mean, std): no randomness."""
    raise NotImplementedError


def sampler_weights(targets: list[int]) -> torch.Tensor:
    """For WeightedRandomSampler: each example's weight = 1 / the size of its class.
    A float tensor of shape (len(targets),)."""
    raise NotImplementedError


def class_weights(targets: list[int], n_classes: int) -> torch.Tensor:
    """For F.cross_entropy(weight=…): N / (n_classes · n_c) for every class c (N = all
    examples, n_c = the examples of class c). ValueError when a class has no examples."""
    raise NotImplementedError


def per_class_accuracy(predicted: torch.Tensor, y: torch.Tensor, n_classes: int) -> list[float]:
    """For every class c: the share of the examples of class c that were predicted as c.
    float("nan") for a class with no examples."""
    raise NotImplementedError
