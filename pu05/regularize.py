"""PU05: regularization — a split, dropout and BatchNorm by hand, early stopping, an MLP, fit.

    python -m pytest pu05

Until a function is written it raises NotImplementedError and its tests fail.
"""

import copy  # noqa: F401

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

# ── written for you (the loop of topic 4) ────────────────────────────


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer) -> float:
    """One epoch in training mode; the mean loss per example."""
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    """(mean loss per example, accuracy) in evaluation mode."""
    model.eval()
    loss, correct = 0.0, 0
    for xb, yb in loader:
        scores = model(xb)
        loss += F.cross_entropy(scores, yb, reduction="sum").item()
        correct += (scores.argmax(dim=1) == yb).sum().item()
    n = len(loader.dataset)
    return loss / n, correct / n


# ── your part ────────────────────────────────────────────────────────


def split(
    x: torch.Tensor, y: torch.Tensor, val_fraction: float = 0.2, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(train_x, train_y, val_x, val_y): a random order from seed, round(n * val_fraction)
    examples for validation, the rest for training. No example is in both parts."""
    raise NotImplementedError


def dropout(x: torch.Tensor, p: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Training-mode dropout by hand: each element becomes 0 with probability p, the
    others are divided by (1 - p). p outside [0, 1): ValueError. No nn.Dropout or F.dropout."""
    raise NotImplementedError


def batch_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Batch normalization by hand for x of shape (N, features), training mode, no γ or β:
    (x - mean) / sqrt(var + eps) per feature, var divided by N."""
    raise NotImplementedError


class EarlyStopping:
    """Early stopping on the validation loss.

    step(val_loss, model) is called once per epoch. It remembers the lowest loss
    (best_loss), its epoch (best_epoch, counted from 1) and a copy of the model's
    weights, and returns True when the loss wasn't lower `patience` times in a row.
    restore(model) loads the best weights back.
    """

    def __init__(self, patience: int):
        self.patience = patience
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.best_state: dict | None = None
        self.epoch = 0

    def step(self, val_loss: float, model: nn.Module) -> bool:
        raise NotImplementedError

    def restore(self, model: nn.Module) -> None:
        raise NotImplementedError


def make_mlp(
    n_inputs: int, hidden: list[int], n_classes: int, dropout: float = 0.0, batchnorm: bool = False
) -> nn.Sequential:
    """Flatten, then for every hidden size: Linear, BatchNorm1d (if batchnorm), ReLU,
    Dropout(dropout) (if dropout > 0); then a last Linear."""
    raise NotImplementedError


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    patience: int | None = None,
) -> list[dict]:
    """Trains with torch.optim.AdamW(lr=lr, weight_decay=weight_decay).

    After every epoch appends {"epoch": e (from 1), "train_loss": …, "val_loss": …,
    "val_accuracy": …}. With patience, stops early (EarlyStopping on val_loss) and
    restores the best weights before returning. Returns the list.
    """
    raise NotImplementedError
