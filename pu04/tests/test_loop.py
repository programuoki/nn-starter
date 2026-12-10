"""Tests of PU04 part 1 (don't change this file: the teacher sees it if it changes)."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from pu04.train import evaluate, make_loader, train_epoch


def blobs(n_per_class: int = 30, seed: int = 0):
    """Three well separated groups of points in 2-D: classes 0, 1, 2."""
    g = torch.Generator().manual_seed(seed)
    centres = torch.tensor([[0.0, 3.0], [3.0, -2.0], [-3.0, -2.0]])
    x = torch.cat([c + 0.5 * torch.randn(n_per_class, 2, generator=g) for c in centres])
    y = torch.arange(3).repeat_interleave(n_per_class)
    return x, y


def test_make_loader_batches():
    x, y = blobs(10)  # 30 examples
    loader = make_loader(x, y, batch_size=8, shuffle=False)
    sizes = [len(xb) for xb, _ in loader]
    assert sizes == [8, 8, 8, 6]
    assert len(loader.dataset) == 30


def test_make_loader_keeps_order_without_shuffle():
    x, y = blobs(10)
    loader = make_loader(x, y, batch_size=7, shuffle=False)
    assert torch.equal(torch.cat([yb for _, yb in loader]), y)
    assert torch.equal(torch.cat([xb for xb, _ in loader]), x)


def test_make_loader_shuffle_is_seeded():
    x, y = blobs(10)
    first = torch.cat([yb for _, yb in make_loader(x, y, 4, shuffle=True, seed=3)])
    again = torch.cat([yb for _, yb in make_loader(x, y, 4, shuffle=True, seed=3)])
    other = torch.cat([yb for _, yb in make_loader(x, y, 4, shuffle=True, seed=4)])
    assert torch.equal(first, again), "the same seed must give the same order"
    assert not torch.equal(first, y), "shuffle=True must change the order"
    assert not torch.equal(first, other)
    assert sorted(first.tolist()) == sorted(y.tolist())


def test_train_epoch_returns_weighted_mean():
    x, y = blobs(10)  # batches of 8, 8, 8 and 6
    torch.manual_seed(0)
    model = nn.Linear(2, 3)
    expected = F.cross_entropy(model(x), y).item()  # lr = 0: the model doesn't change
    still = torch.optim.SGD(model.parameters(), lr=0.0)
    got = train_epoch(model, make_loader(x, y, 8, shuffle=False), still)
    assert isinstance(got, float)
    assert got == pytest.approx(expected, rel=1e-5)


def test_train_epoch_learns():
    x, y = blobs()
    torch.manual_seed(0)
    model = nn.Linear(2, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = make_loader(x, y, 16, shuffle=True)
    losses = [train_epoch(model, loader, optimizer) for _ in range(10)]
    assert losses[-1] < losses[0] / 2
    assert model.training, "train_epoch puts the model in training mode"


def test_evaluate():
    x, y = blobs()
    torch.manual_seed(1)
    model = nn.Linear(2, 3)
    before = [p.clone() for p in model.parameters()]
    loss, acc = evaluate(model, make_loader(x, y, 7, shuffle=False))
    assert loss == pytest.approx(F.cross_entropy(model(x), y).item(), rel=1e-5)
    assert acc == pytest.approx((model(x).argmax(dim=1) == y).float().mean().item())
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert all(p.grad is None for p in model.parameters()), "evaluate computes no gradients"
    assert not model.training, "evaluate puts the model in evaluation mode"
