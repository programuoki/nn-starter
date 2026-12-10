# PU07: duomenys

7 tema. Faile `data.py` parašyk:

| Kas | Ką daro |
|---|---|
| `FolderDataset(root, transform=None, mode="RGB")` | `root/<klasė>/<paveikslėlis>`: klasės, `targets`, `__len__`, `__getitem__` |
| `mean_std(dataset)` | kiekvieno kanalo vidurkis ir standartinis nuokrypis |
| `train_transform(size, mean, std)` | `RandomResizedCrop`, `RandomHorizontalFlip`, `ToTensor`, `Normalize` |
| `eval_transform(size, mean, std)` | `Resize`, `CenterCrop`, `ToTensor`, `Normalize` |
| `sampler_weights(targets)` | `WeightedRandomSampler` svoriai: 1 / klasės dydis |
| `class_weights(targets, n_classes)` | nuostolio svoriai N / (k · n_c) |
| `per_class_accuracy(predicted, y, n_classes)` | kiekvienos klasės tikslumas |

Testai: `python -m pytest pu07`. Kai praeina visi, atiduok: `git tag pu07` ir `git push origin pu07`.

---

# PU07: data

Topic 7. Write the parts of `data.py` listed above: a folder `Dataset`,
per-channel mean and standard deviation, the training and evaluation
transforms, and the weights and per-class accuracy for unequal classes.

Tests: `python -m pytest pu07`. When they all pass, hand it in:
`git tag pu07` and `git push origin pu07`.
