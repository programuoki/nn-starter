# PU05: reguliarizacija

5 tema. Faile `regularize.py` parašyk:

| Kas | Ką daro |
|---|---|
| `split(x, y, val_fraction=0.2, seed=0)` | išmaišo ir atskiria `round(n · val_fraction)` pavyzdžių validavimui |
| `dropout(x, p, generator=None)` | dropout ranka (be `nn.Dropout`): nuliai su tikimybe `p`, likę ÷ (1 − p) |
| `batch_norm(x, eps=1e-5)` | BatchNorm ranka kiekvienam požymiui, be γ ir β |
| `EarlyStopping(patience)` | `step(val_loss, model)` → `True`, kai laikas stoti; `restore(model)` |
| `make_mlp(n_inputs, hidden, n_classes, dropout=0.0, batchnorm=False)` | `Flatten`, `Linear` [+ `BatchNorm1d`] + `ReLU` [+ `Dropout`] …, `Linear` |
| `fit(model, train_loader, val_loader, epochs, lr, weight_decay, patience)` | `AdamW`, epochų rezultatai, ankstyvas stabdymas su atkūrimu |

`train_epoch` ir `evaluate` jau parašytos.

Testai: `python -m pytest pu05`. Kai praeina visi, atiduok: `git tag pu05` ir `git push origin pu05`.

---

# PU05: regularization

Topic 5. Write the parts of `regularize.py` listed above: `split`, `dropout`
and `batch_norm` by hand, `EarlyStopping`, `make_mlp` and `fit`.
`train_epoch` and `evaluate` are already written.

Tests: `python -m pytest pu05`. When they all pass, hand it in:
`git tag pu05` and `git push origin pu05`.
