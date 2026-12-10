"""Tests of project checkpoint P3 (don't change this file: the teacher sees it if it changes).

They don't download ResNet-18's weights (weights=None) and don't use your photos;
the last ones check the project/model.pt you trained and committed.
"""

from pathlib import Path

import pytest
import torch
from PIL import Image

from project.cnn import SmallCNN, Transfer
from project.data import read_categories
from project.evaluate import macro_f1, per_class, split3
from project.predict import load_model, predict, save_model, trained_state

PROJECT = Path(__file__).resolve().parent.parent


def test_split3():
    y = torch.tensor([0] * 20 + [1] * 20 + [2] * 20)
    x = torch.arange(60).float().unsqueeze(1)
    train_x, train_y, val_x, val_y, test_x, test_y = split3(x, y)
    assert torch.bincount(train_y).tolist() == [14, 14, 14]
    assert torch.bincount(val_y).tolist() == [3, 3, 3]
    assert torch.bincount(test_y).tolist() == [3, 3, 3]
    seen = train_x.flatten().tolist() + val_x.flatten().tolist() + test_x.flatten().tolist()
    assert sorted(seen) == list(range(60)), "every example in exactly one part"
    again = split3(x, y)
    assert torch.equal(again[3], val_y) and torch.equal(again[5], test_y), "repeatable"


def test_per_class_and_macro_f1():
    m = torch.tensor([[5, 1, 0], [2, 3, 0], [0, 0, 4]])
    (p0, r0, f0), (p1, r1, f1), (p2, r2, f2) = per_class(m)
    assert (p0, r0) == pytest.approx((5 / 7, 5 / 6))
    assert (p1, r1) == pytest.approx((3 / 4, 3 / 5))
    assert (p2, r2, f2) == pytest.approx((1.0, 1.0, 1.0))
    assert f0 == pytest.approx(2 * p0 * r0 / (p0 + r0))
    assert macro_f1(m) == pytest.approx((f0 + f1 + f2) / 3)
    assert all(type(v) is float for row in per_class(m) for v in row)


def test_per_class_never_divides_by_zero():
    got = [v for row in per_class(torch.tensor([[0, 0], [1, 2]])) for v in row]
    assert got == pytest.approx([0.0, 0.0, 0.0, 1.0, 2 / 3, 0.8])


def test_trained_state_keeps_what_was_trained():
    cnn = SmallCNN(3, size=32)
    assert set(trained_state(cnn)) == set(cnn.state_dict())
    frozen = Transfer(3, weights=None)
    assert set(trained_state(frozen)) == {"net.fc.weight", "net.fc.bias"}
    keys = set(trained_state(Transfer(3, finetune=True, weights=None)))
    assert "net.layer4.0.conv1.weight" in keys and "net.layer4.0.bn1.running_mean" in keys
    assert not any(k.startswith(("net.layer3.", "net.conv1.", "net.bn1.")) for k in keys)


def test_save_and_load_a_cnn(tmp_path):
    torch.manual_seed(0)
    model = SmallCNN(3, size=32)
    meta = {"kind": "cnn", "categories": ["a", "b", "c"], "size": 32}
    save_model(model, meta, tmp_path / "m.pt")
    loaded, loaded_meta = load_model(tmp_path / "m.pt")
    assert loaded_meta == meta and not loaded.training
    x = torch.rand(2, 3, 32, 32)
    model.eval()
    assert torch.allclose(loaded(x), model(x))


def test_save_and_load_a_frozen_resnet(tmp_path):
    torch.manual_seed(0)
    model = Transfer(4, weights=None)
    save_model(model, {"kind": "frozen", "categories": list("abcd"), "size": 64}, tmp_path / "m.pt")
    assert (tmp_path / "m.pt").stat().st_size < 100_000, "only the head is saved"
    loaded, _ = load_model(tmp_path / "m.pt", weights=None)
    assert torch.equal(loaded.net.fc.weight, model.net.fc.weight)


def test_load_refuses_a_wrong_file(tmp_path):
    save_model(SmallCNN(3, size=32), {"kind": "mlp", "categories": list("abc"), "size": 32},
               tmp_path / "m.pt")
    with pytest.raises(ValueError):
        load_model(tmp_path / "m.pt")


def test_predict(tmp_path):
    Image.new("RGB", (50, 40), (200, 30, 30)).save(tmp_path / "photo.png")
    torch.manual_seed(0)
    meta = {"kind": "cnn", "categories": ["a", "b", "c"], "size": 32}
    ranked = predict(SmallCNN(3, size=32), meta, tmp_path / "photo.png")
    assert sorted(c for c, _ in ranked) == ["a", "b", "c"]
    probs = [p for _, p in ranked]
    assert probs == sorted(probs, reverse=True) and sum(probs) == pytest.approx(1.0)


def test_your_model_is_committed():
    path = PROJECT / "model.pt"
    assert path.exists(), "train with python -m project.train_p3, then git add -f project/model.pt"
    assert path.stat().st_size < 40_000_000, "model.pt over 40 MB: save only what was trained"
    model, meta = load_model(path, weights=None)
    assert meta["categories"] == read_categories(PROJECT / "categories.txt")


def test_report_p3_is_filled_in():
    report = (PROJECT / "REPORT.md").read_text(encoding="utf-8")
    assert "## P3" in report, "keep the heading ## P3"
    p3 = report.split("## P3")[1]
    assert "___" not in p3, "fill in every ___ of the P3 part of REPORT.md"
    assert len(p3.strip().splitlines()) >= 6, "copy the P3 part from the template's REPORT.md"
