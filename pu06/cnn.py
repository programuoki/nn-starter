"""PU06: convolutional networks — sizes, convolution and pooling by hand, a small CNN.

    python -m pytest pu06

Until a function is written it raises NotImplementedError and its tests fail.
"""

import torch
import torch.nn.functional as F  # noqa: F401
from torch import nn


def conv_out_size(n: int, k: int, stride: int = 1, padding: int = 0) -> int:
    """The output size of a convolution or pooling: (n + 2·padding − k) // stride + 1."""
    raise NotImplementedError


def conv_params(c_in: int, c_out: int, k: int) -> int:
    """The parameters of nn.Conv2d(c_in, c_out, k): weights and one bias per filter."""
    raise NotImplementedError


def conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int = 1,
    padding: int = 0,
) -> torch.Tensor:
    """Convolution by hand for one picture: x (C_in, H, W), weight (C_out, C_in, k, k),
    bias (C_out,) or None -> (C_out, H_out, W_out). Must equal F.conv2d for one picture.
    No F.conv2d, nn.Conv2d or unfold."""
    raise NotImplementedError


def max_pool2d(x: torch.Tensor, k: int = 2) -> torch.Tensor:
    """Max pooling by hand: x (C, H, W) -> (C, H // k, W // k), the largest value of every
    k×k block; leftover rows and columns are dropped. No F.max_pool2d."""
    raise NotImplementedError


class SmallCNN(nn.Module):
    """Two blocks [Conv2d 3×3, padding 1 → ReLU → MaxPool2d(2)] with channels[0] and
    channels[1] filters, then Flatten and a Linear to n_classes. Input (N, 1, 28, 28)."""

    def __init__(self, n_classes: int = 3, channels: tuple[int, int] = (8, 16)):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


@torch.no_grad()
def shape_trace(model: nn.Module, x: torch.Tensor) -> list[tuple[str, tuple]]:
    """x through model.layers one layer at a time: [(class name, output shape), …]."""
    raise NotImplementedError
