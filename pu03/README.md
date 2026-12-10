# PU03: gradientinis nusileidimas

3 tema. Faile `descent.py` parašyk šešias funkcijas:

| Funkcija | Ką grąžina |
|---|---|
| `mse(pred, target)` | vidutinė kvadratinė paklaida, ranka (be `F.mse_loss`) |
| `mse_grad(pred, target)` | 2(pred − target) / N, ranka |
| `cross_entropy(logits, labels)` | −ln p(teisinga klasė) vidurkis, stabiliai (be `F.cross_entropy`) |
| `numerical_grad(f, x, eps=1e-3)` | gradientas be autograd, po vieną elementą: (f(x + eps) − f(x − eps)) / 2eps |
| `sgd_step(params, lr)` | `p -= lr * p.grad` su `torch.no_grad()`, tada `.grad` išvalomas |
| `fit_line(x, y, lr=0.1, epochs=200)` | (w, b, nuostoliai): tiesė gradientiniu nusileidimu nuo w = b = 0 |

Testai:

```
python -m pytest pu03
```

Kai praeina visi, atiduok: `git tag pu03` ir `git push origin pu03`.

---

# PU03: gradient descent

Topic 3. Write the six functions of `descent.py`: see the table above (no
`F.mse_loss` or `F.cross_entropy`; `numerical_grad` changes one element at a
time and leaves `x` unchanged; `sgd_step` clears the gradients).

Tests: `python -m pytest pu03`. When they all pass, hand it in:
`git tag pu03` and `git push origin pu03`.
