"""Project checkpoint P1: train the baseline MLP on your photos.

    python -m project.train_p1
"""

import torch
import torch.nn.functional as F  # noqa: F401
from torch import nn
from torch.utils.data import DataLoader, TensorDataset  # noqa: F401

from project.data import load_images, read_categories, split
from project.model import BaselineMLP


def train(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epochs: int = 30,
    lr: float = 1e-3,
    batch_size: int = 32,
    seed: int = 0,
) -> list[float]:
    """Adam on batches shuffled with torch.Generator().manual_seed(seed).

    Returns every epoch's mean loss per example (floats).
    """
    raise NotImplementedError


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """The share of x the model classifies correctly (evaluation mode)."""
    raise NotImplementedError


def main(root: str = "project/data/raw") -> None:
    categories = read_categories()
    x, y = load_images(root, categories)
    train_x, train_y, test_x, test_y = split(x, y)
    for i, name in enumerate(categories):
        n_train, n_test = (train_y == i).sum().item(), (test_y == i).sum().item()
        print(f"{name:15} {n_train:4} for training, {n_test:3} for testing")
    torch.manual_seed(0)
    model = BaselineMLP(len(categories))
    losses = train(model, train_x, train_y)
    print(f"loss: epoch 1 {losses[0]:.3f}, epoch {len(losses)} {losses[-1]:.3f}")
    print(f"train accuracy {accuracy(model, train_x, train_y):.3f}")
    print(f"test accuracy  {accuracy(model, test_x, test_y):.3f}")
    print(f"random guessing {1 / len(categories):.3f}")


if __name__ == "__main__":
    main()
