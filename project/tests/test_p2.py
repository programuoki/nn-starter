"""Tests of project checkpoint P2 (don't change this file: the teacher sees it if it changes).

They don't download ResNet-18's weights (weights=None) and don't use your photos.
"""

from pathlib import Path

import pytest
import torch
from torch import nn

from project.cnn import SmallCNN, Transfer, to_imagenet
from project.train_p1 import accuracy, train
from project.train_p2 import confusion_matrix

PROJECT = Path(__file__).resolve().parent.parent


def test_to_imagenet():
    x = torch.zeros(2, 3, 4, 4)
    x[:, 1] = 1.0
    out = to_imagenet(x)
    assert out.shape == (2, 3, 4, 4)
    assert out[0, 0, 0, 0].item() == pytest.approx(-0.485 / 0.229, abs=1e-4)
    assert out[1, 1, 3, 3].item() == pytest.approx((1 - 0.456) / 0.224, abs=1e-4)


@pytest.mark.parametrize("size", [32, 64])
def test_small_cnn(size):
    model = SmallCNN(4, size=size)
    kinds = [type(m).__name__ for m in model.layers]
    assert kinds == ["Conv2d", "ReLU", "MaxPool2d", "Conv2d", "ReLU", "MaxPool2d", "Flatten",
                     "Linear"]
    want = (27 + 1) * 16 + (144 + 1) * 32 + 32 * (size // 4) ** 2 * 4 + 4
    assert sum(p.numel() for p in model.parameters()) == want
    assert model(torch.zeros(2, 3, size, size)).shape == (2, 4)


def trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_transfer_frozen():
    model = Transfer(3, weights=None)
    assert trainable(model) == 512 * 3 + 3
    assert model(torch.zeros(2, 3, 64, 64)).shape == (2, 3)
    model.train()
    assert not model.net.bn1.training, "the frozen part keeps ImageNet's BatchNorm statistics"
    assert not model.net.layer4.training
    assert model.net.fc.training


def test_transfer_finetune():
    model = Transfer(5, finetune=True, weights=None)
    assert trainable(model) == 8_393_728 + 512 * 5 + 5
    model.train()
    assert not model.net.layer3.training and model.net.layer4.training
    model.eval()
    assert not model.net.layer4.training


def test_confusion_matrix():
    class Says(nn.Module):  # a "model" whose prediction is the first pixel's value
        def forward(self, x):
            return nn.functional.one_hot(x[:, 0].long(), 3).float()

    y = torch.tensor([0, 0, 1, 1, 2, 2, 2])
    predicted = torch.tensor([[0.0], [1], [1], [1], [2], [0], [2]])
    m = confusion_matrix(Says(), predicted, y, 3)
    assert m.dtype == torch.int64
    assert m.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 2]]


def test_small_cnn_learns_left_or_right():
    torch.manual_seed(0)
    x = torch.zeros(40, 3, 32, 32)
    x[:20, :, :, :16] = 1
    x[20:, :, :, 16:] = 1
    y = torch.tensor([0] * 20 + [1] * 20)
    model = SmallCNN(2, size=32)
    train(model, x, y, epochs=15, lr=0.01)
    assert accuracy(model, x, y) == 1.0


def test_report_p2_is_filled_in():
    report = (PROJECT / "REPORT.md").read_text(encoding="utf-8")
    assert "## P2" in report and "## P3" in report, "keep the headings ## P2 and ## P3"
    p2 = report.split("## P2")[1].split("## P3")[0]
    assert "___" not in p2, "fill in every ___ of the P2 part of REPORT.md"
    assert len(p2.strip().splitlines()) >= 5, "copy the P2 part from the template's REPORT.md"
