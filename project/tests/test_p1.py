"""Tests of project checkpoint P1 (don't change this file: the teacher sees it if it changes).

They use small pictures made in a temporary folder, not your photos, so they
run in CI, where your photos aren't.
"""

from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from project.data import load_image, load_images, read_categories, split
from project.model import BaselineMLP
from project.train_p1 import accuracy, train

PROJECT = Path(__file__).resolve().parent.parent


def test_your_categories():
    names = read_categories(PROJECT / "categories.txt")
    assert 3 <= len(names) <= 5


def test_read_categories(tmp_path):
    f = tmp_path / "categories.txt"
    f.write_text("# my categories\n\n  cat \ndog\n# not this\nrabbit\n", encoding="utf-8")
    assert read_categories(f) == ["cat", "dog", "rabbit"]
    for bad in ["cat\ndog\n", "a\nb\nc\nd\ne\nf\n", "cat\ndog\ncat\n"]:
        f.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            read_categories(f)


def test_load_image_shape_and_range(tmp_path):
    Image.new("RGBA", (40, 20), (255, 0, 0, 128)).save(tmp_path / "a.png")
    Image.new("L", (25, 50), 128).save(tmp_path / "b.png")
    a = load_image(tmp_path / "a.png")
    b = load_image(tmp_path / "b.png", size=16)
    assert a.shape == (3, 32, 32) and a.dtype == torch.float32
    assert b.shape == (3, 16, 16)
    assert a[0].mean().item() == pytest.approx(1.0) and a[1].max().item() == 0.0
    assert b.min().item() == pytest.approx(128 / 255)


def test_load_image_turns_phone_photos_upright(tmp_path):
    img = Image.new("RGB", (64, 32), (255, 255, 255))
    img.paste((0, 0, 0), (0, 0, 32, 32))  # the left half black
    exif = Image.Exif()
    exif[0x0112] = 6  # EXIF orientation: show it turned 90° clockwise
    img.save(tmp_path / "phone.jpg", exif=exif)
    x = load_image(tmp_path / "phone.jpg")
    assert x[:, :8, :].mean() < 0.2, "turned upright, the black half is at the top"
    assert x[:, -8:, :].mean() > 0.8


def make_photos(root: Path) -> None:
    """3 categories; files named so their order is known; brightness = order."""
    colours = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1)}
    names = ["a.png", "b.PNG", "c.Png"]
    for cat, (r, g, b) in colours.items():
        (root / cat).mkdir()
        for i, name in enumerate(names):
            v = 250 - 50 * i
            Image.new("RGB", (48, 36), (r * v, g * v, b * v)).save(root / cat / name)
        (root / cat / "notes.txt").write_text("not an image")
    (root / "other").mkdir()
    Image.new("RGB", (8, 8)).save(root / "other" / "x.png")


def test_load_images(tmp_path):
    make_photos(tmp_path)
    x, y = load_images(tmp_path, ["green", "red", "blue"], size=8)
    assert x.shape == (9, 3, 8, 8) and x.dtype == torch.float32
    assert y.dtype == torch.int64 and y.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    green = x[:3, 1].mean(dim=(1, 2))
    assert torch.allclose(green, torch.tensor([250, 200, 150]) / 255, atol=1e-3)
    assert x[3:6, 0].mean() > 0.5 and x[3:6, 1].max() == 0


def test_load_images_missing_or_empty(tmp_path):
    make_photos(tmp_path)
    with pytest.raises(ValueError):
        load_images(tmp_path, ["red", "green", "purple"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        load_images(tmp_path, ["red", "green", "empty"])


def test_split():
    y = torch.tensor([0] * 10 + [1] * 10 + [2] * 5)
    x = torch.arange(25).float().reshape(25, 1)
    train_x, train_y, test_x, test_y = split(x, y, test_fraction=0.2, seed=0)
    assert [(test_y == c).sum().item() for c in range(3)] == [2, 2, 1]
    assert len(train_y) == 20
    ids = sorted(train_x.flatten().tolist() + test_x.flatten().tolist())
    assert ids == list(range(25)), "every example is in exactly one part"
    assert torch.equal(y[train_x.flatten().long()], train_y)
    assert train_x.flatten().tolist() == sorted(train_x.flatten().tolist())
    again = split(x, y, test_fraction=0.2, seed=0)
    assert torch.equal(again[2], test_x), "the same seed gives the same split"
    other = split(x, y, test_fraction=0.2, seed=1)
    assert not torch.equal(other[2], test_x)


def test_baseline_mlp():
    model = BaselineMLP(4)
    kinds = [type(m) for m in model.layers]
    assert kinds == [nn.Flatten, nn.Linear, nn.ReLU, nn.Linear]
    assert sum(p.numel() for p in model.parameters()) == 3072 * 128 + 128 + 128 * 4 + 4
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 4)
    assert BaselineMLP(3, size=16, hidden=10)(torch.zeros(1, 3, 16, 16)).shape == (1, 3)


def colour_data(n_per_class: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    base = torch.eye(3).reshape(3, 3, 1, 1)  # red, green, blue
    noise = [0.4 * torch.rand(n_per_class, 3, 8, 8, generator=g) for _ in range(3)]
    x = torch.cat([base[c] * 0.6 + noise[c] for c in range(3)])
    return x, torch.arange(3).repeat_interleave(n_per_class)


def test_train_learns_and_repeats():
    x, y = colour_data(20, seed=0)
    test_x, test_y = colour_data(10, seed=1)
    torch.manual_seed(0)
    model = BaselineMLP(3, size=8, hidden=16)
    losses = train(model, x, y, epochs=30)
    assert len(losses) == 30 and all(isinstance(v, float) for v in losses)
    assert losses[-1] < losses[0]
    assert accuracy(model, test_x, test_y) >= 0.9
    torch.manual_seed(0)
    again = train(BaselineMLP(3, size=8, hidden=16), x, y, epochs=30)
    assert again == pytest.approx(losses)


def test_report_is_filled_in():
    report = (PROJECT / "REPORT.md").read_text(encoding="utf-8")
    p1 = report.split("## P2")[0]
    assert "___" not in p1, "fill in every ___ of the P1 part of REPORT.md"
    for name in read_categories(PROJECT / "categories.txt"):
        assert name in p1, f"REPORT.md doesn't mention the category {name!r}"
