"""Tests of PU04 part 2 (don't change this file: the teacher sees it if it changes)."""

import pytest
import torch
from torch import nn

from pu04.train import MLP, fit, make_loader


def rings(n: int, seed: int):
    """Two rings around (0, 0): class 0 at radius 1, class 1 at radius 2."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 2
    radius = 1.0 + y.float() + 0.1 * torch.randn(n, generator=g)
    angle = 6.2832 * torch.rand(n, generator=g)
    return torch.stack([radius * angle.cos(), radius * angle.sin()], dim=1), y


def test_mlp_layers():
    model = MLP(784, [64, 32], 3)
    kinds = [type(m) for m in model.layers]
    assert kinds == [nn.Flatten, nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
    n = sum(p.numel() for p in model.parameters())
    assert n == 784 * 64 + 64 + 64 * 32 + 32 + 32 * 3 + 3
    assert model(torch.zeros(5, 1, 28, 28)).shape == (5, 3)


def test_mlp_no_hidden_is_linear():
    model = MLP(10, [], 4)
    assert [type(m) for m in model.layers] == [nn.Flatten, nn.Linear]
    assert model(torch.zeros(2, 10)).shape == (2, 4)


@pytest.mark.parametrize(
    "name, kind", [("tanh", nn.Tanh), ("sigmoid", nn.Sigmoid), ("gelu", nn.GELU)]
)
def test_mlp_activation(name, kind):
    model = MLP(4, [8, 8], 2, activation=name)
    assert sum(isinstance(m, kind) for m in model.layers) == 2


def test_mlp_unknown_activation():
    with pytest.raises(ValueError):
        MLP(4, [8], 2, activation="swish")


def test_fit_history_and_learning():
    torch.manual_seed(0)
    train = make_loader(*rings(400, seed=0), batch_size=32, shuffle=True)
    test = make_loader(*rings(200, seed=1), batch_size=200, shuffle=False)
    model = MLP(2, [16], 2)
    history = fit(model, train, test, epochs=40, lr=0.03)
    assert [h["epoch"] for h in history] == list(range(1, 41))
    assert set(history[0]) == {"epoch", "train_loss", "test_loss", "test_accuracy"}
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert history[-1]["test_accuracy"] >= 0.95


def test_fit_sgd_and_unknown_optimizer():
    torch.manual_seed(0)
    data = make_loader(*rings(100, seed=0), batch_size=20, shuffle=False)
    history = fit(MLP(2, [8], 2), data, data, epochs=2, lr=0.1, optimizer="sgd")
    assert len(history) == 2
    with pytest.raises(ValueError):
        fit(MLP(2, [8], 2), data, data, epochs=1, lr=0.1, optimizer="rmsprop")


def test_linear_cannot_separate_rings():
    torch.manual_seed(0)
    train = make_loader(*rings(400, seed=0), batch_size=32, shuffle=True)
    test = make_loader(*rings(200, seed=1), batch_size=200, shuffle=False)
    history = fit(MLP(2, [], 2), train, test, epochs=40, lr=0.03)
    assert history[-1]["test_accuracy"] < 0.75, "one line can't separate two rings"
