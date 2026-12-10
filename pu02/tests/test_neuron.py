"""Tests of PU02 part 2 (don't change this file: the teacher sees it if it changes)."""

import pytest
import torch
from torch import nn

from pu02.tensor_ops import accuracy, linear, predict, softmax


def test_linear():
    x = torch.tensor([[0.2, 0.9, 0.1], [1.0, 0.0, 0.5]])
    w = torch.tensor([[0.5, 0.6, 0.4], [-1.0, 0.2, 0.3], [0.1, -0.8, 0.9]])
    b = torch.tensor([0.06, 0.0, 0.1])
    expected = torch.tensor([[0.74, 0.01, -0.51], [0.76, -0.85, 0.65]])
    assert torch.allclose(linear(x, w, b), expected, atol=1e-6)


def test_linear_matches_nn_linear():
    torch.manual_seed(1)
    layer = nn.Linear(784, 3)
    x = torch.rand(20, 784)
    with torch.no_grad():
        expected = layer(x)
        got = linear(x, layer.weight, layer.bias)
    assert got.shape == (20, 3)
    assert torch.allclose(got, expected, atol=1e-5)


def test_linear_shapes_differ():
    with pytest.raises(ValueError, match=r"784"):
        linear(torch.rand(5, 10), torch.rand(3, 784), torch.rand(3))


def test_softmax():
    p = softmax(torch.tensor([[2.0, 1.0, 0.1], [0.0, 0.0, 0.0]]))
    assert torch.allclose(p[0], torch.tensor([0.659, 0.2424, 0.0986]), atol=1e-3)
    assert torch.allclose(p[1], torch.full((3,), 1 / 3))
    torch.manual_seed(2)
    logits = torch.randn(8, 5) * 3
    assert torch.allclose(softmax(logits), torch.softmax(logits, dim=1), atol=1e-6)


def test_softmax_is_stable():
    p = softmax(torch.tensor([[1000.0, 1000.0], [1000.0, 0.0]]))
    assert not torch.isnan(p).any()
    assert torch.allclose(p, torch.tensor([[0.5, 0.5], [1.0, 0.0]]))


def test_predict():
    logits = torch.tensor([[0.1, 2.0, -1.0], [3.0, 0.0, 0.0], [-5.0, -4.0, -0.5]])
    got = predict(logits)
    assert got.dtype == torch.int64
    assert got.tolist() == [1, 0, 2]


def test_accuracy():
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    got = accuracy(logits, torch.tensor([0, 1, 1, 2]))
    assert isinstance(got, float)
    assert got == pytest.approx(0.5)
    assert accuracy(logits, torch.tensor([0, 2, 1, 1])) == pytest.approx(1.0)
