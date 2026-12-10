"""PU01: a neuron and a layer by hand, in plain Python (no PyTorch yet).

Write the six functions below. Each one has its tests in tests/test_pu01.py:

    python -m pytest pu01

Until a function is written it raises NotImplementedError and its tests fail.
"""


def weighted_sum(inputs: list[float], weights: list[float], bias: float) -> float:
    """Return w1*x1 + w2*x2 + ... + wn*xn + bias.

    Raise ValueError when inputs and weights have different lengths.
    weighted_sum([1.0, 2.0], [0.5, -1.0], 0.25) == -1.25
    """
    raise NotImplementedError


def relu(z: float) -> float:
    """ReLU: z when z > 0, else 0.0."""
    raise NotImplementedError


def sigmoid(z: float) -> float:
    """The sigmoid 1 / (1 + e^(-z)): squeezes any number into (0, 1).

    sigmoid(0) == 0.5. Use math.exp.
    """
    raise NotImplementedError


def neuron(
    inputs: list[float], weights: list[float], bias: float, activation: str = "relu"
) -> float:
    """One neuron: the weighted sum, then the activation ("relu" or "sigmoid").

    Raise ValueError for any other activation name.
    """
    raise NotImplementedError


def layer(
    inputs: list[float],
    weight_rows: list[list[float]],
    biases: list[float],
    activation: str = "relu",
) -> list[float]:
    """A layer: one neuron per row of weights, all reading the same inputs.

    weight_rows[i] and biases[i] belong to neuron i, so the layer returns
    len(weight_rows) numbers. Raise ValueError when the number of rows and
    the number of biases differ.
    """
    raise NotImplementedError


def count_parameters(layer_sizes: list[int]) -> int:
    """How many weights and biases a fully connected network has.

    layer_sizes lists the size of the input, then of every layer, e.g.
    [784, 128, 10]: 784 inputs, a hidden layer of 128 neurons, 10 outputs.
    Each neuron has one weight per input and one bias.
    count_parameters([2, 3]) == 2 * 3 + 3 == 9
    """
    raise NotImplementedError
