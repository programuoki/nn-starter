"""Project checkpoint P1: the baseline model."""

import torch
from torch import nn


class BaselineMLP(nn.Module):
    """Flatten, Linear(3 * size * size, hidden), ReLU, Linear(hidden, n_classes),
    in self.layers (an nn.Sequential). The input is (N, 3, size, size).
    """

    def __init__(self, n_classes: int, size: int = 32, hidden: int = 128):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
