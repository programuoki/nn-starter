"""Project checkpoint P3: a validation part, and every category's precision, recall and F1."""

import torch

from project.data import split  # noqa: F401


def split3(
    x: torch.Tensor, y: torch.Tensor, val_fraction: float = 0.15, test_fraction: float = 0.15,
    seed: int = 0,
) -> tuple[torch.Tensor, ...]:
    """(train_x, train_y, val_x, val_y, test_x, test_y), stratified and repeatable.

    First P1's split takes the test part (test_fraction of every class), then split
    takes the validation part from what is left, with the fraction
    val_fraction / (1 - test_fraction), so it is val_fraction of the whole. Both
    calls use the same seed.
    """
    raise NotImplementedError


def per_class(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    """(precision, recall, F1) of every class of a confusion matrix ([t, p]: true t,
    predicted p), as floats. precision = right / predicted as the class, recall =
    right / truly the class, F1 = 2 · P · R / (P + R); 0.0 wherever a denominator is 0."""
    raise NotImplementedError


def macro_f1(matrix: torch.Tensor) -> float:
    """The mean of every class's F1: each category counts the same, however many photos."""
    raise NotImplementedError


def show_metrics(matrix: torch.Tensor, names: list[str]) -> None:
    print(f"{'':15} precision  recall     F1")
    for name, (p, r, f1) in zip(names, per_class(matrix)):
        print(f"{name:15} {p:9.3f} {r:7.3f} {f1:6.3f}")
    print(f"{'macro F1':15} {macro_f1(matrix):24.3f}")
