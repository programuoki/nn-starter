# PU08: perkėlimo mokymasis

8 tema. Faile `transfer.py` parašyk:

| Kas | Ką daro |
|---|---|
| `freeze(model)`, `unfreeze(module)` | `requires_grad` visiems parametrams |
| `replace_head(model, n_classes)` | nauja `model.fc` |
| `count_trainable(model)` | (mokomi parametrai, visi parametrai) |
| `build_transfer(n_classes, finetune=False, weights=None)` | ResNet-18: užšaldyti, [atšildyti `layer4`], nauja galva |
| `to_rgb(x, size=64)` | dydis, 3 kanalai, ImageNet normalizavimas |
| `extract_features(model, x, batch_size=64)` | `fc` įvestys kiekvienam paveikslėliui |

Testai nieko nesiunčia (`weights=None`): `python -m pytest pu08`. Kai praeina visi, atiduok: `git tag pu08` ir `git push origin pu08`.

---

# PU08: transfer learning

Topic 8. Write the parts of `transfer.py` listed above. The tests build
ResNet-18 without its ImageNet weights, so they run offline.

Tests: `python -m pytest pu08`. When they all pass, hand it in:
`git tag pu08` and `git push origin pu08`.
