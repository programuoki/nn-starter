"""Tests of PU05 (don't change this file: the teacher sees it if it changes)."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pu05.regularize import EarlyStopping, batch_norm, dropout, evaluate, fit, make_mlp, split


def loader(x, y, shuffle=True):
    order = torch.Generator().manual_seed(0)
    return DataLoader(TensorDataset(x, y), batch_size=32, shuffle=shuffle, generator=order)


def rings(n: int, seed: int):
    """Two rings around (0, 0): class 0 at radius 1, class 1 at radius 2."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 2
    radius = 1.0 + y.float() + 0.1 * torch.randn(n, generator=g)
    angle = 6.2832 * torch.rand(n, generator=g)
    return torch.stack([radius * angle.cos(), radius * angle.sin()], dim=1), y


# ── split ────────────────────────────────────────────────────────────


def test_split_sizes_and_no_overlap():
    x = torch.arange(50).float().unsqueeze(1)
    y = torch.arange(50) % 2
    train_x, train_y, val_x, val_y = split(x, y, val_fraction=0.2, seed=0)
    assert (len(train_x), len(train_y), len(val_x), len(val_y)) == (40, 40, 10, 10)
    seen = train_x[:, 0].tolist() + val_x[:, 0].tolist()
    assert sorted(seen) == list(range(50)), "every example exactly once"
    assert torch.equal(train_y, train_x[:, 0].long() % 2), "the pairs (x, y) stay together"
    assert torch.equal(val_y, val_x[:, 0].long() % 2)


def test_split_is_shuffled_and_seeded():
    x = torch.arange(100).float().unsqueeze(1)
    y = torch.zeros(100, dtype=torch.long)
    a, b, c = split(x, y, 0.3, seed=1), split(x, y, 0.3, seed=1), split(x, y, 0.3, seed=2)
    assert torch.equal(a[2], b[2]), "the same seed gives the same split"
    assert not torch.equal(a[2], c[2]), "another seed gives another split"
    assert not torch.equal(a[2][:, 0], torch.arange(30).float()), "shuffle before splitting"


# ── dropout ──────────────────────────────────────────────────────────


def test_dropout_zero_changes_nothing():
    x = torch.randn(4, 5)
    assert torch.equal(dropout(x, 0.0), x)


def test_dropout_values_and_mean():
    x = torch.full((10_000,), 2.0)
    out = dropout(x, 0.25, generator=torch.Generator().manual_seed(0))
    kept = out != 0
    assert torch.allclose(out[kept], torch.full_like(out[kept], 2.0 / 0.75)), "divide by 1 - p"
    assert 0.72 < kept.float().mean().item() < 0.78, "about 75 % kept"
    assert abs(out.mean().item() - 2.0) < 0.05, "the mean stays the same"


def test_dropout_uses_the_generator():
    x = torch.ones(1000)
    a = dropout(x, 0.5, generator=torch.Generator().manual_seed(3))
    b = dropout(x, 0.5, generator=torch.Generator().manual_seed(3))
    assert torch.equal(a, b)


@pytest.mark.parametrize("p", [-0.1, 1.0, 1.5])
def test_dropout_bad_p(p):
    with pytest.raises(ValueError):
        dropout(torch.ones(3), p)


# ── batch_norm ───────────────────────────────────────────────────────


def test_batch_norm_lesson_numbers():
    x = torch.tensor([[2.0, 10.0], [4.0, 20.0], [6.0, 60.0]])
    expected = torch.tensor([[-1.2247, -0.9258], [0.0, -0.4629], [1.2247, 1.3887]])
    assert torch.allclose(batch_norm(x), expected, atol=1e-3)


def test_batch_norm_matches_pytorch():
    torch.manual_seed(0)
    x = torch.randn(16, 5) * 3 + 7
    expected = nn.BatchNorm1d(5, affine=False)(x)
    assert torch.allclose(batch_norm(x), expected, atol=1e-5)


# ── EarlyStopping ────────────────────────────────────────────────────


def test_early_stopping_stops_and_restores_the_best():
    model = nn.Linear(1, 1)
    stopper = EarlyStopping(patience=2)
    answers = []
    for loss in [1.0, 0.8, 0.85, 0.9]:
        with torch.no_grad():
            model.weight.fill_(loss)  # weights that tell the epochs apart
        answers.append(stopper.step(loss, model))
    assert answers == [False, False, False, True]
    assert (stopper.best_epoch, stopper.best_loss) == (2, 0.8)
    stopper.restore(model)
    assert model.weight.item() == pytest.approx(0.8), "restore a COPY of the best weights"


def test_early_stopping_a_new_best_resets_the_count():
    model = nn.Linear(1, 1)
    stopper = EarlyStopping(patience=2)
    answers = [stopper.step(loss, model) for loss in [1.0, 0.9, 0.95, 0.85, 0.9, 0.95]]
    assert answers == [False, False, False, False, False, True]
    assert stopper.best_epoch == 4


# ── make_mlp ─────────────────────────────────────────────────────────


def test_make_mlp_plain():
    model = make_mlp(784, [64, 32], 3)
    kinds = [type(m) for m in model]
    assert kinds == [nn.Flatten, nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear]
    assert model(torch.zeros(5, 1, 28, 28)).shape == (5, 3)


def test_make_mlp_dropout_and_batchnorm():
    model = make_mlp(10, [8], 2, dropout=0.3, batchnorm=True)
    kinds = [type(m) for m in model]
    assert kinds == [nn.Flatten, nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Dropout, nn.Linear]
    assert model[4].p == 0.3
    assert model(torch.randn(4, 10)).shape == (4, 2)


# ── fit ──────────────────────────────────────────────────────────────


def test_fit_history_and_learning():
    torch.manual_seed(0)
    train, val = rings(200, seed=0), rings(100, seed=1)
    model = make_mlp(2, [16], 2)
    history = fit(model, loader(*train), loader(*val, shuffle=False), epochs=30, lr=0.03)
    assert [h["epoch"] for h in history] == list(range(1, 31))
    assert set(history[0]) == {"epoch", "train_loss", "val_loss", "val_accuracy"}
    assert history[-1]["val_accuracy"] >= 0.9


def test_fit_early_stopping_restores_the_best_epoch():
    torch.manual_seed(0)
    # random labels: the network can only memorise them, so the validation loss rises
    train = torch.randn(64, 20), torch.randint(0, 2, (64,))
    val = torch.randn(64, 20), torch.randint(0, 2, (64,))
    model = make_mlp(20, [128], 2)
    val_loader = loader(*val, shuffle=False)
    history = fit(model, loader(*train), val_loader, epochs=200, lr=0.01, patience=5)
    assert len(history) < 200, "it should stop early"
    best = min(h["val_loss"] for h in history)
    assert evaluate(model, val_loader)[0] == pytest.approx(best, abs=1e-5), "best weights back"


def test_fit_weight_decay_shrinks_the_weights():
    norms = []
    for weight_decay in [0.0, 1.0]:
        torch.manual_seed(0)
        train = rings(200, seed=0)
        model = make_mlp(2, [16], 2)
        fit(model, loader(*train), loader(*train, shuffle=False), epochs=20, lr=0.03,
            weight_decay=weight_decay)
        norms.append(sum(p.norm().item() for p in model.parameters()))
    assert norms[1] < 0.8 * norms[0], "weight_decay must reach the optimizer"
