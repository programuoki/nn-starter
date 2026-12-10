# PU09: sekos

9 tema. Faile `sequences.py` parašyk:

| Kas | Ką daro |
|---|---|
| `build_vocab(text)` | (stoi, itos): skirtingi simboliai surikiuoti |
| `encode(text, stoi)`, `decode(ids, itos)` | tekstas ↔ indeksai |
| `make_windows(ids, length)` | (x, y): langai ir tie patys langai vienu žingsniu vėliau |
| `causal_mask(n)` | kur žiūrėti negalima |
| `attention(q, k, v, causal=False)` | (išvestis, svoriai), parašyta ranka |
| `positional_encoding(n, d)` | sinusinės pozicijos |
| `CharLSTM(vocab, emb, hidden)` | Embedding → LSTM → Linear |
| `generate(model, start, n, context)` | godžiai po vieną simbolį |

Testai: `python -m pytest pu09`. Kai praeina visi, atiduok: `git tag pu09` ir `git push origin pu09`.

---

# PU09: sequences

Topic 9. Write the parts of `sequences.py` listed above.

Tests: `python -m pytest pu09`. When they all pass, hand it in:
`git tag pu09` and `git push origin pu09`.
