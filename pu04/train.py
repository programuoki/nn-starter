"""PU04: the training loop (part 1) and a multilayer network (part 2).

    python -m pytest pu04/tests/test_loop.py     # part 1
    python -m pytest pu04                        # the whole task

Until a function is written it raises NotImplementedError and its tests fail.
"""

import torch
import torch.nn.functional as F  # noqa: F401
from torch import nn
from torch.utils.data import DataLoader, TensorDataset  # noqa: F401

# ── part 1: the training loop ────────────────────────────────────────


def make_loader(
    x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool, seed: int = 0
) -> DataLoader:
    """A DataLoader over the pairs (x[i], y[i]).

    When shuffle is True, the order comes from torch.Generator().manual_seed(seed),
    so the same seed gives the same order.
    """
    raise NotImplementedError


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer) -> float:
    """One epoch: for every batch zero_grad, forward, cross-entropy, backward, step.

    Puts the model in training mode first. Returns the mean loss per example
    (each batch's loss weighted by its size), as a float.
    """
    raise NotImplementedError


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    """(mean cross-entropy loss per example, accuracy) over the loader's data.

    Evaluation mode, no gradients, no change to the model.
    """
    raise NotImplementedError


# ── part 2: a multilayer network ─────────────────────────────────────

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "gelu": nn.GELU}


class MLP(nn.Module):
    """Flatten, then Linear + activation for every hidden size, then a last Linear.

    MLP(784, [64, 32], 3) = Flatten, Linear(784, 64), ReLU, Linear(64, 32), ReLU,
    Linear(32, 3). activation is one of ACTIVATIONS' keys, else ValueError.
    The layers are in self.layers (an nn.Sequential).
    """

    def __init__(
        self, n_inputs: int, hidden: list[int], n_classes: int, activation: str = "relu"
    ):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    optimizer: str = "adam",
) -> list[dict]:
    """Train for `epochs` epochs with "adam" or "sgd" (else ValueError).

    Returns one dict per epoch: {"epoch": 1, 2, …, "train_loss": …,
    "test_loss": …, "test_accuracy": …} (floats from train_epoch and evaluate).
    """
    raise NotImplementedError
