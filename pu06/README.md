# PU06: konvoliuciniai tinklai

6 tema. Faile `cnn.py` parašyk:

| Kas | Ką daro |
|---|---|
| `conv_out_size(n, k, stride=1, padding=0)` | išvesties dydis: (n + 2p − k) // s + 1 |
| `conv_params(c_in, c_out, k)` | `nn.Conv2d(c_in, c_out, k)` parametrų skaičius |
| `conv2d(x, weight, bias=None, stride=1, padding=0)` | konvoliucija ranka vienam paveikslėliui (C_in, H, W) |
| `max_pool2d(x, k=2)` | max pooling ranka (C, H, W) |
| `SmallCNN(n_classes=3, channels=(8, 16))` | du blokai Conv → ReLU → MaxPool, `Flatten`, `Linear` |
| `shape_trace(model, x)` | kiekvieno sluoksnio vardas ir išvesties forma |

Testai: `python -m pytest pu06`. Kai praeina visi, atiduok: `git tag pu06` ir `git push origin pu06`.

---

# PU06: convolutional networks

Topic 6. Write the parts of `cnn.py` listed above: the output size and the
parameter count, convolution and max pooling by hand (no `F.conv2d`,
`nn.Conv2d`, `unfold` or `F.max_pool2d`), `SmallCNN` and `shape_trace`.

Tests: `python -m pytest pu06`. When they all pass, hand it in:
`git tag pu06` and `git push origin pu06`.
