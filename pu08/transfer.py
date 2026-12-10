"""PU08: transfer learning — freeze, a new head, unfreeze a block, ImageNet input, features.

    python -m pytest pu08

The tests build ResNet-18 WITHOUT downloading weights (weights=None), so they run offline.
Until a function is written it raises NotImplementedError and its tests fail.
"""

import torch
import torch.nn.functional as F  # noqa: F401
from torch import nn
from torchvision.models import resnet18  # noqa: F401

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def freeze(model: nn.Module) -> nn.Module:
    """requires_grad = False for every parameter of model; returns model."""
    raise NotImplementedError


def unfreeze(module: nn.Module) -> nn.Module:
    """requires_grad = True for every parameter of module; returns module."""
    raise NotImplementedError


def replace_head(model: nn.Module, n_classes: int) -> nn.Module:
    """model.fc becomes a new nn.Linear(model.fc.in_features, n_classes) (trainable);
    returns model."""
    raise NotImplementedError


def count_trainable(model: nn.Module) -> tuple[int, int]:
    """(parameters with requires_grad, all parameters), counted as numbers, not tensors."""
    raise NotImplementedError


def build_transfer(n_classes: int, finetune: bool = False, weights=None) -> nn.Module:
    """resnet18(weights=weights), everything frozen, layer4 unfrozen when finetune,
    then a new head for n_classes."""
    raise NotImplementedError


def to_rgb(x: torch.Tensor, size: int = 64) -> torch.Tensor:
    """(N, 1 or 3, H, W) with values 0…1 -> (N, 3, size, size): resized with
    F.interpolate(mode="bilinear", align_corners=False), a grey channel repeated 3
    times, then normalized with IMAGENET_MEAN and IMAGENET_STD."""
    raise NotImplementedError


@torch.no_grad()
def extract_features(model: nn.Module, x: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
    """The inputs of model.fc for every picture of x (already prepared by to_rgb), in
    evaluation mode and in batches of batch_size: (N, model.fc.in_features). model.fc
    must be the same object afterwards (put it back)."""
    raise NotImplementedError
