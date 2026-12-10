# PU04: mokymo ciklas ir daugiasluoksnis tinklas

4 tema. Faile `train.py` parašyk penkias dalis:

| Dalis | Kas | Ką daro |
|---|---|---|
| 1 | `make_loader(x, y, batch_size, shuffle, seed=0)` | `DataLoader` per `(x[i], y[i])`; maišo tik su `shuffle=True`, tvarka iš `seed` |
| 1 | `train_epoch(model, loader, optimizer)` | viena epocha; grąžina vidutinį nuostolį pavyzdžiui (svertinį) |
| 1 | `evaluate(model, loader)` | `(vidutinis nuostolis, tikslumas)` be gradientų, `model.eval()` |
| 2 | `MLP(n_inputs, hidden, n_classes, activation="relu")` | `Flatten`, po `Linear` + aktyvavimą kiekvienam paslėptam sluoksniui, paskutinis `Linear` |
| 2 | `fit(model, train_loader, test_loader, epochs, lr, optimizer="adam")` | mokymas su `"adam"` ar `"sgd"`; kiekvienos epochos rezultatų sąrašas |

Testai:

```
python -m pytest pu04/tests/test_loop.py     # 1 dalis
python -m pytest pu04                        # visa užduotis
```

Kai praeina visi, atiduok: `git tag pu04` ir `git push origin pu04`.

---

# PU04: the training loop and a multilayer network

Topic 4. Write the five parts of `train.py` (see the table above):
`make_loader`, `train_epoch`, `evaluate` (part 1), `MLP` and `fit` (part 2).

Tests: `python -m pytest pu04/tests/test_loop.py` (part 1),
`python -m pytest pu04` (the whole task). When they all pass, hand it in:
`git tag pu04` and `git push origin pu04`.
