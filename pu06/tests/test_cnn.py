"""Tests of PU06 (don't change this file: the teacher sees it if it changes)."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from pu06.cnn import SmallCNN, conv2d, conv_out_size, conv_params, max_pool2d, shape_trace

# ── sizes and parameters ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "n, k, stride, padding, want",
    [(28, 3, 1, 0, 26), (28, 3, 1, 1, 28), (28, 3, 2, 1, 14), (32, 5, 1, 2, 32),
     (28, 3, 2, 0, 13), (7, 2, 2, 0, 3)],
)
def test_conv_out_size(n, k, stride, padding, want):
    assert conv_out_size(n, k, stride, padding) == want


@pytest.mark.parametrize("c_in, c_out, k", [(1, 8, 3), (8, 16, 3), (3, 16, 5), (64, 128, 1)])
def test_conv_params_match_pytorch(c_in, c_out, k):
    want = sum(p.numel() for p in nn.Conv2d(c_in, c_out, k).parameters())
    assert conv_params(c_in, c_out, k) == want


# ── conv2d by hand ───────────────────────────────────────────────────


def test_conv2d_lesson_example():
    line = torch.zeros(1, 5, 5)
    line[0, :, 2] = 1
    edge = torch.tensor([[[[-1.0, 0, 1], [-1, 0, 1], [-1, 0, 1]]]])
    want = torch.tensor([[[3.0, 0, -3], [3, 0, -3], [3, 0, -3]]])
    assert torch.equal(conv2d(line, edge), want)


@pytest.mark.parametrize("stride, padding", [(1, 0), (1, 1), (2, 0), (2, 1)])
def test_conv2d_matches_pytorch(stride, padding):
    g = torch.Generator().manual_seed(stride * 10 + padding)
    x = torch.randn(3, 9, 8, generator=g)
    weight = torch.randn(4, 3, 3, 3, generator=g)
    bias = torch.randn(4, generator=g)
    want = F.conv2d(x[None], weight, bias, stride=stride, padding=padding)[0]
    got = conv2d(x, weight, bias, stride=stride, padding=padding)
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-5)


def test_conv2d_without_bias():
    g = torch.Generator().manual_seed(5)
    x, weight = torch.randn(2, 6, 6, generator=g), torch.randn(1, 2, 2, 2, generator=g)
    assert torch.allclose(conv2d(x, weight), F.conv2d(x[None], weight)[0], atol=1e-5)


# ── max_pool2d by hand ───────────────────────────────────────────────


def test_max_pool_lesson_example():
    grid = torch.tensor([[[1.0, 3, 2, 0], [0, 2, 1, 4], [5, 1, 0, 2], [2, 0, 3, 1]]])
    assert torch.equal(max_pool2d(grid), torch.tensor([[[3.0, 4], [5, 3]]]))


@pytest.mark.parametrize("shape, k", [((3, 8, 8), 2), ((2, 7, 9), 2), ((1, 9, 9), 3)])
def test_max_pool_matches_pytorch(shape, k):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(1))
    assert torch.equal(max_pool2d(x, k), F.max_pool2d(x[None], k)[0])


# ── SmallCNN and shape_trace ─────────────────────────────────────────


def test_small_cnn_layers_and_parameters():
    model = SmallCNN()
    kinds = [type(m).__name__ for m in model.layers]
    assert kinds == ["Conv2d", "ReLU", "MaxPool2d", "Conv2d", "ReLU", "MaxPool2d", "Flatten",
                     "Linear"]
    assert sum(p.numel() for p in model.parameters()) == 3603
    assert model(torch.zeros(5, 1, 28, 28)).shape == (5, 3)


def test_small_cnn_other_sizes():
    model = SmallCNN(n_classes=5, channels=(4, 6))
    assert model(torch.zeros(2, 1, 28, 28)).shape == (2, 5)
    want = (9 + 1) * 4 + (36 + 1) * 6 + 6 * 7 * 7 * 5 + 5
    assert sum(p.numel() for p in model.parameters()) == want


def test_shape_trace():
    trace = shape_trace(SmallCNN(), torch.zeros(1, 1, 28, 28))
    assert trace == [
        ("Conv2d", (1, 8, 28, 28)),
        ("ReLU", (1, 8, 28, 28)),
        ("MaxPool2d", (1, 8, 14, 14)),
        ("Conv2d", (1, 16, 14, 14)),
        ("ReLU", (1, 16, 14, 14)),
        ("MaxPool2d", (1, 16, 7, 7)),
        ("Flatten", (1, 784)),
        ("Linear", (1, 3)),
    ]


def test_small_cnn_learns_bright_left_or_right():
    """A bright left half against a bright right half: the CNN must learn it in a few steps."""
    torch.manual_seed(0)
    x = torch.zeros(40, 1, 28, 28)
    x[:20, :, :, :14] = 1
    x[20:, :, :, 14:] = 1
    y = torch.tensor([0] * 20 + [1] * 20)
    model = SmallCNN(n_classes=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(30):
        optimizer.zero_grad()
        F.cross_entropy(model(x), y).backward()
        optimizer.step()
    assert (model(x).argmax(dim=1) == y).float().mean() == 1.0
