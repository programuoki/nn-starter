# PU02: tenzoriai ir neuronas

2 tema. Faile `tensor_ops.py` parašyk aštuonias funkcijas su PyTorch, be
Python ciklų per taškus ar pavyzdžius.

| Dalis | Funkcija | Ką grąžina |
|---|---|---|
| 1 | `pixels_to_tensor(rows)` | 0–255 taškai → `float32` `(1, H, W)`, reikšmės 0…1; `ValueError`, kai sąrašas tuščias ar eilutės skirtingo ilgio |
| 1 | `make_batch(pictures)` | `(C, H, W)` sąrašas → `(N, C, H, W)`; `ValueError`, kai tuščias ar formos skiriasi |
| 1 | `flatten(batch)` | `(N, C, H, W)` → `(N, C·H·W)` |
| 1 | `standardize(batch)` | (x − vidurkis) / nuokrypis visam paketui; nuliai, kai nuokrypis < 1e-6 |
| 2 | `linear(x, weight, bias)` | `x @ weight.T + bias`; `ValueError`, kai formos nedera |
| 2 | `softmax(logits)` | stabilus softmax kiekvienai eilutei |
| 2 | `predict(logits)` | didžiausio įverčio klasė kiekvienai eilutei |
| 2 | `accuracy(logits, labels)` | teisingų spėjimų dalis (`float`) |

Testai:

```
python -m pytest pu02/tests/test_tensors.py     # 1 dalis
python -m pytest pu02                           # visa užduotis
```

Kai praeina visi, atiduok: `git tag pu02` ir `git push origin pu02`.

---

# PU02: tensors and a neuron

Topic 2. Write the eight functions of `tensor_ops.py` with PyTorch, with no
Python loops over pixels or examples: see the table above. Part 1 (the first
four) belongs to the lesson "Tensors and PyTorch basics", part 2 to "A neuron
from scratch".

Tests: `python -m pytest pu02/tests/test_tensors.py` (part 1),
`python -m pytest pu02` (all). When they all pass, hand it in:
`git tag pu02` and `git push origin pu02`.
