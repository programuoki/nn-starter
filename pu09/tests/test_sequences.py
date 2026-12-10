"""Tests of PU09 (don't change this file: the teacher sees it if it changes)."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from pu09.sequences import (
    CharLSTM,
    attention,
    build_vocab,
    causal_mask,
    decode,
    encode,
    generate,
    make_windows,
    positional_encoding,
)


def test_vocab_encode_decode():
    stoi, itos = build_vocab("labas, ąžuolas")
    assert itos == sorted(set("labas, ąžuolas"))
    assert all(itos[stoi[c]] == c for c in itos)
    ids = encode("ąžuolas", stoi)
    assert ids.dtype == torch.int64 and ids.shape == (7,)
    assert decode(ids, itos) == "ąžuolas"
    assert decode(ids.tolist(), itos) == "ąžuolas"


def test_make_windows():
    x, y = make_windows(torch.arange(6), 3)
    assert x.tolist() == [[0, 1, 2], [1, 2, 3], [2, 3, 4]]
    assert y.tolist() == [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    with pytest.raises(ValueError):
        make_windows(torch.arange(3), 3)


def test_causal_mask():
    m = causal_mask(3)
    assert m.dtype == torch.bool
    assert m.tolist() == [[False, True, True], [False, False, True], [False, False, False]]


def test_attention_by_hand():
    q = torch.tensor([[1.0, 0.0]])
    k = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    v = torch.tensor([[10.0], [20.0]])
    out, w = attention(q, k, v)
    e = math.exp(1 / math.sqrt(2))
    assert w[0].tolist() == pytest.approx([e / (e + 1), 1 / (e + 1)])
    assert out.item() == pytest.approx(10 * e / (e + 1) + 20 / (e + 1))


@pytest.mark.parametrize("causal", [False, True])
def test_attention_matches_pytorch(causal):
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 3, 5, 4), torch.randn(2, 3, 5, 4), torch.randn(2, 3, 5, 6)
    out, w = attention(q, k, v, causal=causal)
    assert out.shape == (2, 3, 5, 6) and w.shape == (2, 3, 5, 5)
    want = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert torch.allclose(out, want, atol=1e-5)
    assert torch.allclose(w.sum(dim=-1), torch.ones(2, 3, 5))
    if causal:
        assert (w[..., 0, 1:] == 0).all(), "the first place may only look at itself"


def test_positional_encoding():
    pe = positional_encoding(5, 4)
    assert pe.shape == (5, 4)
    assert pe[0].tolist() == pytest.approx([0.0, 1.0, 0.0, 1.0])
    assert pe[1, 0].item() == pytest.approx(math.sin(1))
    assert pe[3, 2].item() == pytest.approx(math.sin(3 / 100))
    assert pe[3, 3].item() == pytest.approx(math.cos(3 / 100))


def test_char_lstm_shapes_and_parameters():
    model = CharLSTM(10, emb=4, hidden=8)
    assert isinstance(model.lstm, nn.LSTM) and model.lstm.batch_first
    assert model(torch.zeros(3, 7, dtype=torch.int64)).shape == (3, 7, 10)
    lstm = 4 * 8 * (4 + 8) + 2 * 4 * 8
    assert sum(p.numel() for p in model.parameters()) == 10 * 4 + lstm + 8 * 10 + 10


def test_char_lstm_learns_a_pattern():
    torch.manual_seed(0)
    ids = torch.tensor([0, 1, 2] * 20)
    x, y = make_windows(ids, 6)
    model = CharLSTM(3, emb=4, hidden=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(60):
        optimizer.zero_grad()
        F.cross_entropy(model(x).reshape(-1, 3), y.reshape(-1)).backward()
        optimizer.step()
    assert generate(model, [0, 1], 6, context=6) == [0, 1, 2, 0, 1, 2, 0, 1]


def test_generate_uses_the_last_context_ids():
    class Next(nn.Module):  # says "the last id + 1", and remembers what it got
        def forward(self, x):
            self.seen = x.tolist()
            return F.one_hot((x + 1) % 5, 5).float()

    model = Next()
    model.train()
    assert generate(model, [0, 1, 2], 3, context=2) == [0, 1, 2, 3, 4, 0]
    assert model.seen == [[3, 4]]
    assert not model.training
