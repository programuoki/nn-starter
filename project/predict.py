"""Project checkpoint P3: save what was trained, load it again, and classify a photo.

    python -m project.predict photo.jpg [more photos]
"""

import sys
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights

from project.cnn import SmallCNN, Transfer, to_imagenet  # noqa: F401
from project.data import load_image  # noqa: F401
from project.model import BaselineMLP

MODEL_PATH = "project/model.pt"


def build(meta: dict, weights=ResNet18_Weights.DEFAULT) -> nn.Module:
    """An untrained model of meta's kind: "mlp", "cnn", "frozen" or "finetune"."""
    n, size, kind = len(meta["categories"]), meta["size"], meta["kind"]
    if kind == "mlp":
        return BaselineMLP(n, size=size)
    if kind == "cnn":
        return SmallCNN(n, size=size)
    if kind in ("frozen", "finetune"):
        return Transfer(n, finetune=kind == "finetune", weights=weights)
    raise ValueError(f"unknown kind {kind!r}")


def trained_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Only what training changed: for every module (model.named_modules()) that has a
    parameter of its own with requires_grad, all its own parameters and buffers
    (recurse=False), under their state_dict names ("net.fc.weight", …), detached copies.
    A frozen ResNet-18 then keeps only its head: a few KB instead of 45 MB."""
    raise NotImplementedError


def save_model(model: nn.Module, meta: dict, path: str | Path = MODEL_PATH) -> None:
    torch.save({"meta": meta, "state": trained_state(model)}, path)


def load_model(path: str | Path = MODEL_PATH, weights=ResNet18_Weights.DEFAULT):
    """(model, meta): torch.load(path, weights_only=True), build(meta, weights), then
    load_state_dict(state, strict=False); ValueError if the file has a key the model
    doesn't have, or one of another shape. The model is returned in evaluation mode."""
    raise NotImplementedError


@torch.no_grad()
def predict(model: nn.Module, meta: dict, path: str | Path) -> list[tuple[str, float]]:
    """(category, probability) for one photo, most likely first: the photo loaded as in
    P1 at meta["size"], to_imagenet for "frozen" and "finetune", softmax of the
    model's output in evaluation mode."""
    raise NotImplementedError


def main(paths: list[str]) -> None:
    if not paths:
        sys.exit("usage: python -m project.predict photo.jpg [more photos]")
    model, meta = load_model()
    for path in paths:
        ranked = predict(model, meta, path)
        print(f"{Path(path).name}: " + ", ".join(f"{c} {p:.2f}" for c, p in ranked))


if __name__ == "__main__":
    main(sys.argv[1:])
