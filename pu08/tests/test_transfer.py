"""Tests of PU08 (don't change this file: the teacher sees it if it changes).

They use ResNet-18 without its ImageNet weights (weights=None): nothing is downloaded.
"""

import pytest
import torch
from torch import nn
from torchvision.models import resnet18

from pu08.transfer import (
    build_transfer,
    count_trainable,
    extract_features,
    freeze,
    replace_head,
    to_rgb,
    unfreeze,
)

RESNET18 = 11_689_512
LAYER4 = 8_393_728


def test_freeze_and_unfreeze():
    model = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))
    assert freeze(model) is model
    assert not any(p.requires_grad for p in model.parameters())
    assert unfreeze(model[1]) is model[1]
    assert [p.requires_grad for p in model.parameters()] == [False, False, True, True]


def test_replace_head():
    model = freeze(resnet18(weights=None))
    assert replace_head(model, 5) is model
    assert (model.fc.in_features, model.fc.out_features) == (512, 5)
    assert all(p.requires_grad for p in model.fc.parameters()), "the new head must learn"
    assert model(torch.zeros(2, 3, 64, 64)).shape == (2, 5)


def test_count_trainable():
    model = resnet18(weights=None)
    assert count_trainable(model) == (RESNET18, RESNET18)
    freeze(model)
    trainable, total = count_trainable(model)
    assert (trainable, total) == (0, RESNET18)
    assert type(trainable) is int and type(total) is int


@pytest.mark.parametrize("n_classes", [3, 5])
def test_build_transfer_frozen(n_classes):
    model = build_transfer(n_classes)
    head = 512 * n_classes + n_classes
    assert count_trainable(model) == (head, RESNET18 - 513_000 + head)


def test_build_transfer_finetune():
    model = build_transfer(3, finetune=True)
    assert count_trainable(model)[0] == LAYER4 + 1539
    assert not any(p.requires_grad for p in model.layer3.parameters())
    assert all(p.requires_grad for p in model.layer4.parameters())


def test_to_rgb_grey():
    x = torch.zeros(2, 1, 28, 28)
    x[:, :, :, 14:] = 1.0  # the right half white
    out = to_rgb(x, size=56)
    assert out.shape == (2, 3, 56, 56)
    assert out[0, 0, 0, 0].item() == pytest.approx(-0.485 / 0.229, abs=1e-4)
    assert out[0, 1, 0, -1].item() == pytest.approx((1 - 0.456) / 0.224, abs=1e-4)
    assert out[0, 2, 0, -1].item() == pytest.approx((1 - 0.406) / 0.225, abs=1e-4)


def test_to_rgb_colour_keeps_channels():
    x = torch.zeros(1, 3, 8, 8)
    x[:, 0] = 1.0  # pure red
    out = to_rgb(x, size=8)
    assert out[0, 0, 4, 4].item() == pytest.approx((1 - 0.485) / 0.229, abs=1e-4)
    assert out[0, 1, 4, 4].item() == pytest.approx(-0.456 / 0.224, abs=1e-4)


def test_extract_features():
    torch.manual_seed(0)
    model = build_transfer(3)
    head = model.fc
    model.train()
    x = to_rgb(torch.rand(5, 1, 28, 28), size=32)
    f = extract_features(model, x, batch_size=2)
    assert f.shape == (5, 512)
    assert model.fc is head, "put the head back"
    assert not model.training, "features are taken in evaluation mode"
    assert torch.allclose(model.fc(f), model(x), atol=1e-5)
    assert not f.requires_grad
