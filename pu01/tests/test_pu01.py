"""Tests of PU01 (don't change this file: the teacher sees it if it changes)."""

import math
from pathlib import Path

import pytest

from pu01.neuron import count_parameters, layer, neuron, relu, sigmoid, weighted_sum


def test_weighted_sum():
    assert weighted_sum([1.0, 2.0], [0.5, -1.0], 0.25) == pytest.approx(-1.25)
    assert weighted_sum([0.2, 0.9, 0.1], [1.0, 0.5, -2.0], 0.0) == pytest.approx(0.45)
    assert weighted_sum([], [], 3.0) == pytest.approx(3.0)


def test_weighted_sum_lengths_differ():
    with pytest.raises(ValueError):
        weighted_sum([1.0, 2.0], [1.0], 0.0)


def test_relu():
    assert relu(2.5) == 2.5
    assert relu(-3.0) == 0.0
    assert relu(0.0) == 0.0


def test_sigmoid():
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(2.0) == pytest.approx(1 / (1 + math.exp(-2.0)))
    assert 0.0 < sigmoid(-30.0) < 0.001
    assert 0.999 < sigmoid(30.0) < 1.0


def test_neuron():
    x, w = [1.0, 2.0], [0.5, -1.0]
    assert neuron(x, w, 0.25) == 0.0  # relu(-1.25)
    assert neuron(x, w, 2.0) == pytest.approx(0.5)  # relu(0.5)
    assert neuron(x, w, 0.25, "sigmoid") == pytest.approx(sigmoid(-1.25))


def test_neuron_unknown_activation():
    with pytest.raises(ValueError):
        neuron([1.0], [1.0], 0.0, "tanh?")


def test_layer():
    x = [1.0, 2.0]
    rows = [[0.5, -1.0], [1.0, 1.0], [-1.0, 0.0]]
    out = layer(x, rows, [2.0, 0.0, 0.5])
    assert out == pytest.approx([0.5, 3.0, 0.0])
    assert len(layer(x, rows, [0.0, 0.0, 0.0], "sigmoid")) == 3


def test_layer_rows_and_biases_differ():
    with pytest.raises(ValueError):
        layer([1.0], [[1.0], [2.0]], [0.0])


def test_count_parameters():
    assert count_parameters([2, 3]) == 9
    assert count_parameters([2, 3, 1]) == 13
    assert count_parameters([784, 128, 10]) == 101_770


def test_categories_chosen():
    """project/categories.txt: 3 to 5 different categories, one per line."""
    path = Path(__file__).resolve().parents[2] / "project" / "categories.txt"
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    names = [ln for ln in lines if ln and not ln.startswith("#")]
    assert 3 <= len(names) <= 5, f"write 3 to 5 categories, found {len(names)}: {names}"
    assert len({n.lower() for n in names}) == len(names), "the categories must all differ"
