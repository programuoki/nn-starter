"""PU09: sequences — characters as numbers, windows, an LSTM, attention by hand, positions.

    python -m pytest pu09

Until a function is written it raises NotImplementedError and its tests fail.
"""

import math  # noqa: F401

import torch
from torch import nn


def build_vocab(text: str) -> tuple[dict[str, int], list[str]]:
    """(stoi, itos): itos = the different characters of text in sorted order, stoi = each
    character's index in itos."""
    raise NotImplementedError


def encode(text: str, stoi: dict[str, int]) -> torch.Tensor:
    """The characters' indices, a 1-D int64 tensor."""
    raise NotImplementedError


def decode(ids, itos: list[str]) -> str:
    """The text of a list or 1-D tensor of indices."""
    raise NotImplementedError


def make_windows(ids: torch.Tensor, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(x, y), both (len(ids) - length, length): x[i] = ids[i : i + length], y[i] the same
    window one step later. ValueError when ids has no more than `length` elements."""
    raise NotImplementedError


def causal_mask(n: int) -> torch.Tensor:
    """(n, n) bool: True where position i may NOT look at position j (j > i)."""
    raise NotImplementedError


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              causal: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Scaled dot-product attention written out (no F.scaled_dot_product_attention):
    q, k, v are (..., T, d); returns (output (..., T, d_v), weights (..., T, T))."""
    raise NotImplementedError


def positional_encoding(n: int, d: int) -> torch.Tensor:
    """(n, d) sinusoidal positions, d even: for position p and i = 0, 1, …, d/2 − 1
    pe[p, 2i] = sin(p / 10000^(2i/d)) and pe[p, 2i + 1] = cos(p / 10000^(2i/d))."""
    raise NotImplementedError


class CharLSTM(nn.Module):
    """self.embed = Embedding(vocab, emb), self.lstm = LSTM(emb, hidden, batch_first=True),
    self.out = Linear(hidden, vocab). forward: (N, T) int64 -> (N, T, vocab) scores."""

    def __init__(self, vocab: int, emb: int = 16, hidden: int = 64):
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


@torch.no_grad()
def generate(model: nn.Module, start: list[int], n: int, context: int) -> list[int]:
    """start plus n greedy steps: each time the model (in evaluation mode) gets the last
    `context` ids as a (1, T) tensor and the argmax of its last place's scores is added."""
    raise NotImplementedError
