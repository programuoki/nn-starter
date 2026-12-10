"""Tests of PU02 part 1 (don't change this file: the teacher sees it if it changes)."""

import pytest
import torch

from pu02.tensor_ops import flatten, make_batch, pixels_to_tensor, standardize


def test_pixels_to_tensor():
    t = pixels_to_tensor([[0, 255, 51], [102, 0, 255]])
    assert t.shape == (1, 2, 3)
    assert t.dtype == torch.float32
    expected = torch.tensor([[[0.0, 1.0, 0.2], [0.4, 0.0, 1.0]]])
    assert torch.allclose(t, expected)


def test_pixels_to_tensor_bad_rows():
    with pytest.raises(ValueError):
        pixels_to_tensor([])
    with pytest.raises(ValueError):
        pixels_to_tensor([[0, 1, 2], [3, 4]])


def test_make_batch():
    a, b, c = torch.zeros(1, 4, 5), torch.ones(1, 4, 5), torch.full((1, 4, 5), 0.5)
    batch = make_batch([a, b, c])
    assert batch.shape == (3, 1, 4, 5)
    assert torch.equal(batch[1], b)
    colour = make_batch([torch.rand(3, 8, 8) for _ in range(2)])
    assert colour.shape == (2, 3, 8, 8)


def test_make_batch_bad_input():
    with pytest.raises(ValueError):
        make_batch([])
    with pytest.raises(ValueError, match=r"\(1, 4, 4\)"):
        make_batch([torch.zeros(1, 4, 4), torch.zeros(1, 4, 5)])


def test_flatten():
    batch = torch.arange(2 * 3 * 2 * 2, dtype=torch.float32).reshape(2, 3, 2, 2)
    flat = flatten(batch)
    assert flat.shape == (2, 12)
    assert flat[1, 0].item() == 12.0
    assert torch.equal(flat[0], torch.arange(12, dtype=torch.float32))


def test_standardize():
    torch.manual_seed(0)
    batch = torch.rand(10, 1, 6, 6) * 5 + 3
    z = standardize(batch)
    assert z.shape == batch.shape
    assert abs(z.mean().item()) < 1e-5
    assert z.std().item() == pytest.approx(1.0, abs=1e-4)
    assert torch.allclose(z, (batch - batch.mean()) / batch.std(), atol=1e-5)


def test_standardize_constant():
    z = standardize(torch.full((2, 1, 3, 3), 0.7))
    assert torch.equal(z, torch.zeros(2, 1, 3, 3))
