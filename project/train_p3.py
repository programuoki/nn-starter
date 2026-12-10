"""Project checkpoint P3: choose a model on the validation part, test it once, save it.

    python -m project.train_p3
"""

from pathlib import Path

import torch

from project.cnn import SmallCNN, Transfer, to_imagenet
from project.data import load_images, read_categories
from project.evaluate import show_metrics, split3
from project.model import BaselineMLP
from project.predict import MODEL_PATH, save_model
from project.train_p1 import accuracy, train
from project.train_p2 import confusion_matrix, show_matrix

SIZE = 64


def same(t: torch.Tensor) -> torch.Tensor:
    return t


def main(root: str = "project/data/raw") -> None:
    categories = read_categories()
    n = len(categories)
    x, y = load_images(root, categories, size=SIZE)
    train_x, train_y, val_x, val_y, test_x, test_y = split3(x, y)
    print(f"{len(train_x)} training, {len(val_x)} validation, {len(test_x)} test photos")

    candidates = [  # kind, model, input preparation, lr, epochs (as in P2)
        ("mlp", lambda: BaselineMLP(n, size=SIZE), same, 1e-3, 30),
        ("cnn", lambda: SmallCNN(n, size=SIZE), same, 1e-3, 30),
        ("frozen", lambda: Transfer(n), to_imagenet, 1e-3, 15),
        ("finetune", lambda: Transfer(n, finetune=True), to_imagenet, 1e-4, 10),
    ]
    best = None
    for kind, make, prepare, lr, epochs in candidates:
        torch.manual_seed(0)
        model = make()
        train(model, prepare(train_x), train_y, epochs=epochs, lr=lr)
        val = accuracy(model, prepare(val_x), val_y)
        print(f"{kind:9} validation accuracy {val:.3f}")
        if best is None or val > best[0]:
            best = (val, kind, model, prepare)

    _, kind, model, prepare = best
    print(f"\nchosen on validation: {kind}. The test part, once:")
    print(f"test accuracy {accuracy(model, prepare(test_x), test_y):.3f}")
    matrix = confusion_matrix(model, prepare(test_x), test_y, n)
    show_matrix(matrix, categories)
    show_metrics(matrix, categories)

    save_model(model, {"kind": kind, "categories": categories, "size": SIZE})
    print(f"\nsaved {MODEL_PATH}: {Path(MODEL_PATH).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
