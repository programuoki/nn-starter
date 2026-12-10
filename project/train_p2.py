"""Project checkpoint P2: the baseline MLP, a small CNN and ResNet-18 on your photos.

    python -m project.train_p2
"""

import torch
from torch import nn

from project.cnn import SmallCNN, Transfer, to_imagenet
from project.data import load_images, read_categories, split
from project.model import BaselineMLP
from project.train_p1 import accuracy, train


@torch.no_grad()
def confusion_matrix(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, n_classes: int
) -> torch.Tensor:
    """(n_classes, n_classes) int64: element [t, p] = how many examples of the true
    class t the model (in evaluation mode) predicted as p."""
    raise NotImplementedError


def show_matrix(m: torch.Tensor, names: list[str]) -> None:
    print(" " * 15 + "".join(f"{n[:9]:>10}" for n in names))
    for name, row in zip(names, m.tolist()):
        print(f"{name:15}" + "".join(f"{v:10}" for v in row))


def main(root: str = "project/data/raw", size: int = 64) -> None:
    categories = read_categories()
    n = len(categories)
    x, y = load_images(root, categories, size=size)
    train_x, train_y, test_x, test_y = split(x, y)
    print(f"{len(train_x)} photos for training, {len(test_x)} for testing, {size}×{size}")

    def same(t: torch.Tensor) -> torch.Tensor:
        return t

    runs = [  # name, model, input preparation, lr, epochs
        ("baseline MLP", lambda: BaselineMLP(n, size=size), same, 1e-3, 30),
        ("small CNN", lambda: SmallCNN(n, size=size), same, 1e-3, 30),
        ("ResNet-18, frozen", lambda: Transfer(n), to_imagenet, 1e-3, 15),
        ("ResNet-18, layer4 + head", lambda: Transfer(n, finetune=True), to_imagenet, 1e-4, 10),
    ]
    best = None
    for name, make, prepare, lr, epochs in runs:
        torch.manual_seed(0)
        model = make()
        train(model, prepare(train_x), train_y, epochs=epochs, lr=lr)
        train_acc = accuracy(model, prepare(train_x), train_y)
        test_acc = accuracy(model, prepare(test_x), test_y)
        print(f"{name:25} train accuracy {train_acc:.3f} | test accuracy {test_acc:.3f}")
        if best is None or test_acc > best[0]:
            best = (test_acc, name, model, prepare)

    _, name, model, prepare = best
    print(f"\nconfusion matrix of {name} (rows: the true category, columns: the prediction)")
    show_matrix(confusion_matrix(model, prepare(test_x), test_y, n), categories)


if __name__ == "__main__":
    main()
