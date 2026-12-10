"""Project checkpoint P2: a small CNN and a pretrained ResNet-18 for your photos."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18  # noqa: F401

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_imagenet(x: torch.Tensor) -> torch.Tensor:
    """(N, 3, H, W) with values 0…1, normalized with IMAGENET_MEAN and IMAGENET_STD."""
    raise NotImplementedError


class SmallCNN(nn.Module):
    """For (N, 3, size, size), size divisible by 4, in self.layers (an nn.Sequential):
    Conv2d(3, 16, 3, padding=1), ReLU, MaxPool2d(2), Conv2d(16, 32, 3, padding=1), ReLU,
    MaxPool2d(2), Flatten, Linear(32 * (size // 4) ** 2, n_classes)."""

    def __init__(self, n_classes: int, size: int = 64):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Transfer(nn.Module):
    """A ResNet-18 in self.net: every parameter frozen, layer4 unfrozen when finetune,
    and a new trainable head self.net.fc = Linear(512, n_classes).

    train() keeps the frozen part in evaluation mode, so its BatchNorm layers keep
    ImageNet's statistics: only layer4 (when finetune) and the head switch to training.
    The tests pass weights=None (nothing is downloaded); your run uses the default.
    """

    def __init__(self, n_classes: int, finetune: bool = False, weights=ResNet18_Weights.DEFAULT):
        super().__init__()
        raise NotImplementedError

    def train(self, mode: bool = True) -> "Transfer":
        super().train(mode)
        if mode:
            self.net.eval()
            if self.finetune:
                self.net.layer4.train()
            self.net.fc.train()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
