"""Tests of PU07 (don't change this file: the teacher sees it if it changes)."""

import math

import pytest
import torch
from PIL import Image
from torchvision import transforms

from pu07.data import (
    FolderDataset,
    class_weights,
    eval_transform,
    mean_std,
    per_class_accuracy,
    sampler_weights,
    train_transform,
)


@pytest.fixture
def folder(tmp_path):
    """dog/ (3 pictures + a notes file), cat/ (2, one .JPG), a text file at the root."""
    for name, colours in [("dog", [10, 20, 30]), ("cat", [200, 250])]:
        (tmp_path / name).mkdir()
        for i, value in enumerate(colours):
            suffix = ".JPG" if (name, i) == ("cat", 1) else ".png"
            Image.new("RGB", (8, 6), (value, value, value)).save(tmp_path / name / f"{i}{suffix}")
    (tmp_path / "dog" / "notes.txt").write_text("not a picture")
    (tmp_path / "readme.txt").write_text("not a class")
    return tmp_path


# ── FolderDataset ────────────────────────────────────────────────────


def test_folder_classes_files_and_targets(folder):
    data = FolderDataset(folder)
    assert data.classes == ["cat", "dog"], "classes in name order"
    assert len(data) == 5, "only picture files, any case of the suffix"
    assert data.targets == [0, 0, 1, 1, 1]


def test_folder_items(folder):
    data = FolderDataset(folder)
    x, y = data[2]
    assert (tuple(x.shape), x.dtype, y) == ((3, 6, 8), torch.float32, 1)
    assert x.max().item() == pytest.approx(10 / 255), "the first dog picture, as ToTensor gives it"


def test_folder_mode_and_transform(folder):
    data = FolderDataset(folder, transform=transforms.Compose([transforms.ToTensor()]), mode="L")
    assert data[0][0].shape == (1, 6, 8)


def test_folder_turns_photos_upright(tmp_path):
    (tmp_path / "a").mkdir()
    img = Image.new("RGB", (8, 4))
    exif = img.getexif()
    exif[0x0112] = 6  # "rotate 90°": a phone photo taken upright, stored sideways
    img.save(tmp_path / "a" / "photo.jpg", exif=exif)
    assert FolderDataset(tmp_path)[0][0].shape == (3, 8, 4)


# ── mean_std ─────────────────────────────────────────────────────────


def test_mean_std_per_channel():
    first = torch.tensor([[[0.0, 1.0]], [[2.0, 2.0]]])  # (2 channels, 1, 2)
    second = torch.tensor([[[1.0, 0.0]], [[4.0, 4.0]]])
    items = [(first, 0), (second, 1)]
    mean, std = mean_std(items)
    assert torch.allclose(mean, torch.tensor([0.5, 3.0]))
    assert torch.allclose(std, torch.tensor([0.57735, 1.1547]), atol=1e-4)


# ── transforms ───────────────────────────────────────────────────────


def picture(w=40, h=30):
    g = torch.Generator().manual_seed(0)
    pixels = (torch.rand(h, w, 3, generator=g) * 255).byte().numpy()
    return Image.fromarray(pixels)


def test_eval_transform_is_repeatable_and_normalizes():
    halves = Image.new("RGB", (40, 30))
    halves.paste((255, 255, 255), (20, 0, 40, 30))  # left black, right white
    t = eval_transform(16, [0.5, 0.5, 0.5], [0.25, 0.25, 0.25])
    a, b = t(halves), t(halves)
    assert a.shape == (3, 16, 16)
    assert torch.equal(a, b), "no randomness in the evaluation transform"
    assert (a.min().item(), a.max().item()) == pytest.approx((-2.0, 2.0)), "(x − 0.5) / 0.25"


def test_train_transform_is_random_and_sized():
    kinds = [type(s).__name__ for s in train_transform(16, [0.5] * 3, [0.25] * 3).transforms]
    assert kinds == ["RandomResizedCrop", "RandomHorizontalFlip", "ToTensor", "Normalize"]
    t = train_transform(16, [0.5] * 3, [0.25] * 3)
    torch.manual_seed(0)
    outs = [t(picture()) for _ in range(5)]
    assert all(o.shape == (3, 16, 16) for o in outs)
    assert any(not torch.equal(outs[0], o) for o in outs[1:]), "augmentation changes the picture"


# ── unequal classes ──────────────────────────────────────────────────


def test_sampler_weights():
    w = sampler_weights([0, 0, 0, 1, 2, 2])
    assert torch.allclose(w, torch.tensor([1 / 3, 1 / 3, 1 / 3, 1.0, 0.5, 0.5]))
    totals = [w[:3].sum().item(), w[3:4].sum().item(), w[4:].sum().item()]
    assert totals == pytest.approx([1.0, 1.0, 1.0]), "every class weighs the same in total"


def test_class_weights_lesson_numbers():
    targets = [0] * 60 + [1] * 30 + [2] * 10
    assert torch.allclose(class_weights(targets, 3), torch.tensor([0.5556, 1.1111, 3.3333]),
                          atol=1e-3)


def test_class_weights_missing_class():
    with pytest.raises(ValueError):
        class_weights([0, 0, 1], 3)


def test_per_class_accuracy():
    y = torch.tensor([0, 0, 0, 0, 1, 1])
    predicted = torch.tensor([0, 0, 0, 1, 0, 1])
    got = per_class_accuracy(predicted, y, 3)
    assert got[:2] == pytest.approx([0.75, 0.5])
    assert math.isnan(got[2]), "no examples of class 2"
