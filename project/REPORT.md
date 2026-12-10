# Projektas: vaizdų klasifikatorius / Project: an image classifier

Užpildyk tuščias vietas: P1 – 4 temoje, P2 – 8, P3 – 10. Fill in the blanks: P1 in topic 4, P2 in topic 8, P3 in topic 10.

## P1: duomenys ir bazinis MLP / data and a baseline MLP

- Kategorijos / categories: ___
- Nuotraukų kiekvienoje kategorijoje / photos per category: ___
- Iš kur nuotraukos (savo, draugų, internetas – kokia licencija) / where the photos come from (your own, friends', the web – which licence): ___
- Mokymo / testavimo paveikslėlių / training / test pictures: ___ / ___
- Atsitiktinio spėjimo tikslumas (1 / kategorijų skaičius) / random guessing (1 / number of categories): ___
- Bazinio MLP mokymo ir testavimo tikslumas / the baseline MLP's training and test accuracy: ___ / ___
- Kurias kategorijas modelis painioja ir kodėl, tavo manymu / which categories the model mixes up, and why you think so: ___

## P2: CNN arba perkėlimo mokymas / a CNN or transfer learning

- Paveikslėlių dydis / picture size: ___
- Testavimo tikslumas / test accuracy: bazinis MLP / baseline MLP ___, mažas CNN / small CNN ___, ResNet-18 užšaldytas / frozen ___, ResNet-18 + layer4 ___
- Geriausias modelis ir kodėl, tavo manymu / the best model, and why you think so: ___
- Klaidų matrica (nukopijuok iš `train_p2` išvesties) / the confusion matrix (copy it from `train_p2`'s output): ___
- Kurias kategorijas painioja ir ką darytum (daugiau nuotraukų, augmentacija, …) / which categories it mixes up, and what you would do (more photos, augmentation, …): ___
- Ką bandei 5–7 temose (dropout, augmentacija, balansavimas) ir kas pasikeitė / what you tried from topics 5–7 (dropout, augmentation, balancing) and what changed: ___

## P3: demonstracija ir gynimas / a demo and the defence

- Validavimo tikslumai (mlp / cnn / frozen / finetune) / validation accuracies: ___
- Pasirinktas modelis ir kodėl / the chosen model, and why: ___
- Testavimo tikslumas ir makro F1 (vieną kartą) / test accuracy and macro F1 (once): ___
- Silpniausia kategorija (mažiausias F1) ir kodėl, tavo manymu / the weakest category (lowest F1), and why you think so: ___
- `model.pt` dydis / `model.pt`'s size: ___
- Nauja nuotrauka, kurios modelis nematė, ir jo atsakymas / a new photo the model never saw, and its answer: ___
- Kaip užtikrinai, kad testo nuotraukos nepateko į mokymą / how you made sure no test photo got into training: ___
- Ką darytum toliau / what you would do next: ___
