"""PU03: gradient descent, by hand and with autograd.

    python -m pytest pu03

Until a function is written it raises NotImplementedError and its tests fail.
"""

from collections.abc import Callable

import torch


def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The mean of (pred - target) ** 2, as a one-number tensor. Don't use F.mse_loss."""
    raise NotImplementedError


def mse_grad(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """d mse / d pred, by hand: 2 * (pred - target) / N (N = number of elements)."""
    raise NotImplementedError


def cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """The mean over the rows of -ln softmax(logits)[label], as a one-number tensor.

    logits (N, K) are scores, labels (N,) class numbers. Stable: no nan for
    scores of 1000 (use logsumexp or subtract each row's max). Don't use
    F.cross_entropy.
    """
    raise NotImplementedError


def numerical_grad(
    f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, eps: float = 1e-3
) -> torch.Tensor:
    """The gradient of f at x without autograd, one element at a time.

    For each element i: (f(x with x_i + eps) - f(x with x_i - eps)) / (2 * eps).
    f returns a one-number tensor; the result has the shape of x. Don't change x.
    """
    raise NotImplementedError


def sgd_step(params: list[torch.Tensor], lr: float) -> None:
    """One step of gradient descent: p -= lr * p.grad for every p, then clear p.grad.

    Do it inside torch.no_grad(); skip a parameter whose .grad is None.
    """
    raise NotImplementedError


def fit_line(
    x: torch.Tensor, y: torch.Tensor, lr: float = 0.1, epochs: int = 200
) -> tuple[float, float, list[float]]:
    """Fit y ≈ w * x + b by gradient descent, from w = 0 and b = 0.

    Each epoch: the loss with mse, backward(), sgd_step. Return w and b as
    floats and the list of every epoch's loss (floats, before that epoch's step).
    """
    raise NotImplementedError
