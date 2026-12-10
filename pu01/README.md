# PU01: neuronas ir sluoksnis ranka

1 tema. Parašyk `neuron.py` funkcijas paprastu Python (be PyTorch):

| Funkcija | Ką grąžina |
|---|---|
| `weighted_sum(inputs, weights, bias)` | w₁x₁ + … + wₙxₙ + b; `ValueError`, kai ilgiai skiriasi |
| `relu(z)` | z, kai z > 0, kitaip 0.0 |
| `sigmoid(z)` | 1 / (1 + e⁻ᶻ) |
| `neuron(inputs, weights, bias, activation="relu")` | svertinė suma, tada aktyvavimas (`"relu"` arba `"sigmoid"`, kitaip `ValueError`) |
| `layer(inputs, weight_rows, biases, activation="relu")` | po vieną neuroną kiekvienai svorių eilutei |
| `count_parameters(layer_sizes)` | kiek svorių ir poslinkių turi pilnai sujungtas tinklas, pvz. `[784, 128, 10]` → 101 770 |

Ir projektas: faile `project/categories.txt` surašyk **3–5 skirtingas
kategorijas**, kurias atpažins tavo vaizdų klasifikatorius (po vieną
eilutėje).

Testai:

```
python -m pytest pu01
```

Kai praeina visi, atiduok: `git tag pu01` ir `git push origin pu01`.

---

# PU01: a neuron and a layer by hand

Topic 1. Write the functions of `neuron.py` in plain Python (no PyTorch):
see the table above (`ValueError` when lengths differ or the activation
name is unknown). And the project: in `project/categories.txt` list **3–5
different categories** your image classifier will recognise, one per line.

Tests: `python -m pytest pu01`. When they all pass, hand it in:
`git tag pu01` and `git push origin pu01`.
