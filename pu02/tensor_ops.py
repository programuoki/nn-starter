"""PU02: tensors and a neuron, with PyTorch (no Python loops over pixels or examples).

Part 1 (lesson "Tensors and PyTorch basics"): the first four functions.
Part 2 (lesson "A neuron from scratch"): the last four.

    python -m pytest pu02

Until a function is written it raises NotImplementedError and its tests fail.
"""

import torch

# Part 1: tensors


def pixels_to_tensor(rows: list[list[int]]) -> torch.Tensor:
    """Grey pixels 0–255, row by row, as a float32 tensor (1, H, W) with values 0…1.

    Raise ValueError when rows is empty or the rows have different lengths.
    pixels_to_tensor([[0, 255], [51, 0]]) -> tensor([[[0.0, 1.0], [0.2, 0.0]]])
    """
    raise NotImplementedError


def make_batch(pictures: list[torch.Tensor]) -> torch.Tensor:
    """A list of N pictures (C, H, W) as one batch (N, C, H, W).

    Raise ValueError when the list is empty or the shapes differ (name both shapes).
    """
    raise NotImplementedError


def flatten(batch: torch.Tensor) -> torch.Tensor:
    """A batch (N, C, H, W) as (N, C*H*W): one row of numbers per picture."""
    raise NotImplementedError


def standardize(batch: torch.Tensor) -> torch.Tensor:
    """(batch - mean) / std, with the mean and std of the whole batch.

    The result has mean ≈ 0 and std ≈ 1. When std is (almost) 0, below 1e-6 (all
    numbers equal; rounding makes it 1e-8 rather than 0), return zeros of the same shape.
    """
    raise NotImplementedError


# Part 2: a neuron


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """A layer of neurons: x (N, in), weight (out, in), bias (out,) -> (N, out).

    The same as nn.Linear, but don't use it. Raise ValueError when x's columns
    and weight's columns differ (name both shapes).
    """
    raise NotImplementedError


def softmax(logits: torch.Tensor) -> torch.Tensor:
    """Each row of scores (N, K) as probabilities: positive, summing to 1.

    Stable: subtract each row's largest score before torch.exp. Don't use
    torch.softmax.
    """
    raise NotImplementedError


def predict(logits: torch.Tensor) -> torch.Tensor:
    """The class with the largest score in each row: (N, K) -> (N,), int64."""
    raise NotImplementedError


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """The share of rows whose predicted class equals the label, as a float 0.0…1.0."""
    raise NotImplementedError
