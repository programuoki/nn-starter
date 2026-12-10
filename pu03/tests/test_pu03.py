"""Tests of PU03 (don't change this file: the teacher sees it if it changes)."""

import math

import pytest
import torch
import torch.nn.functional as F

from pu03.descent import cross_entropy, fit_line, mse, mse_grad, numerical_grad, sgd_step


def test_mse():
    got = mse(torch.tensor([2.5, 0.0, 2.0]), torch.tensor([3.0, -0.5, 2.0]))
    assert got.item() == pytest.approx(0.5 / 3)
    torch.manual_seed(0)
    a, b = torch.randn(4, 5), torch.randn(4, 5)
    assert torch.allclose(mse(a, b), F.mse_loss(a, b))


def test_mse_grad():
    torch.manual_seed(1)
    pred = torch.randn(6, requires_grad=True)
    target = torch.randn(6)
    F.mse_loss(pred, target).backward()
    assert torch.allclose(mse_grad(pred.detach(), target), pred.grad, atol=1e-6)


def test_cross_entropy():
    logits = torch.tensor([[2.0, 1.0, 0.1], [2.0, 1.0, 0.1]])
    got = cross_entropy(logits, torch.tensor([0, 2]))
    assert got.item() == pytest.approx((0.417 + 2.317) / 2, abs=1e-3)
    torch.manual_seed(2)
    logits, labels = torch.randn(10, 4) * 3, torch.randint(0, 4, (10,))
    assert torch.allclose(cross_entropy(logits, labels), F.cross_entropy(logits, labels))


def test_cross_entropy_uniform_is_ln_k():
    got = cross_entropy(torch.zeros(5, 3), torch.tensor([0, 1, 2, 0, 1]))
    assert got.item() == pytest.approx(math.log(3))


def test_cross_entropy_is_stable():
    got = cross_entropy(torch.tensor([[1000.0, 0.0], [0.0, 1000.0]]), torch.tensor([0, 0]))
    assert not torch.isnan(got)
    assert got.item() == pytest.approx(500.0)


def test_numerical_grad_simple():
    got = numerical_grad(lambda t: (t**2).sum(), torch.tensor([1.0, -2.0, 3.0]))
    assert torch.allclose(got, torch.tensor([2.0, -4.0, 6.0]), atol=1e-2)


def test_numerical_grad_matches_autograd():
    torch.manual_seed(3)
    x, w0 = torch.randn(8, 3), torch.randn(3)
    labels = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])

    def loss(w: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(x * w, labels)

    w = w0.clone().requires_grad_(True)
    loss(w).backward()
    before = w0.clone()
    got = numerical_grad(loss, w0)
    assert torch.equal(w0, before), "numerical_grad must not change x"
    assert torch.allclose(got, w.grad, atol=1e-3)


def test_sgd_step():
    w = torch.tensor([1.0, 2.0], requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    ((w * 2).sum() + 3 * b).backward()
    sgd_step([w, b], lr=0.1)
    assert torch.allclose(w, torch.tensor([0.8, 1.8]))
    assert b.item() == pytest.approx(-0.3)
    assert w.requires_grad, "update in place, don't replace the tensor"
    assert w.grad is None or torch.all(w.grad == 0), "clear the gradients"


def test_sgd_step_skips_missing_grad():
    w = torch.tensor([1.0], requires_grad=True)
    sgd_step([w], lr=0.1)
    assert w.item() == 1.0


def test_fit_line():
    torch.manual_seed(0)
    x = torch.linspace(-1, 1, 50)
    y = 3 * x + 2 + 0.1 * torch.randn(50)
    w, b, losses = fit_line(x, y)
    assert isinstance(w, float) and isinstance(b, float)
    assert w == pytest.approx(3.0, abs=0.1)
    assert b == pytest.approx(2.0, abs=0.1)
    assert len(losses) == 200
    assert losses[-1] < losses[0] / 100


def test_fit_line_loss_decreases_and_is_reproducible():
    x = torch.linspace(0, 1, 20)
    y = -2 * x + 1
    _, _, losses = fit_line(x, y, lr=0.2, epochs=50)
    assert all(b <= a + 1e-9 for a, b in zip(losses, losses[1:]))
    assert fit_line(x, y, lr=0.2, epochs=50) == fit_line(x, y, lr=0.2, epochs=50)
