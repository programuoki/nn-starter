# Neuroniniai tinklai ir giluminis mokymas

Tavo kurso repozitorija. Visos temos ir užduotys aprašytos kurso svetainėje:
https://programuoki.lt/mokymasis/neural-nets/pradzia

Čia rašai pamokų kodą, praktines užduotis `pu01` … `pu09` ir semestro
projektą: savo pasirinktų 3–5 kategorijų vaizdų klasifikatorių.

## Kaip pradėti

1. Susikurk savo kopiją: GitHub'e **Use this template → Create a new
   repository**, pasirink **Private**.
2. Atsisiųsk ją (PyCharm: **Clone Repository**, VS Code: **Clone Git
   Repository**, arba `git clone`).
3. Python 3.12 (tinka 3.10–3.13) ir paketai virtualioje aplinkoje:

   ```
   python -m venv .venv
   .venv\Scripts\activate            (Windows)
   source .venv/bin/activate         (macOS, Linux)
   python -m pip install -r requirements.txt
   ```

4. Patikrink: `python -m pytest pu01` turi paleisti testus (kol užduotis
   neparašyta, jie nepraeina – tai normalu).

GPU nereikia: visos pamokos veikia procesoriumi. Kiekviena pamoka turi
Google Colab užrašinę (`notebooks/`): tas pats kodas naršyklėje, su
nemokamu GPU, kai mokymas užtrunka.

## Užduotys ir testai

Kiekviena praktinė užduotis `puNN/` turi `README.md` (užduotis), failą,
kurį rašai tu, ir duotus testus (`puNN/tests/`). Vienos užduoties testai:

```
python -m pytest pu01
```

Visi testai: `python -m pytest`. Kodo tikrinimas: `ruff check .`
(`ruff check --fix .` daug ką sutvarko pats).

## Atidavimas

Užduotį atiduodi git žyme, kai praeina visi jos testai:

```
git tag pu01
git push origin pu01
```

Žymės `pu01` … `pu09` – praktinės užduotys, `p1` … `p3` – semestro
projekto etapai. Pataisei? `git tag -f pu01`, tada `git push -f origin pu01`.
Aplanko `.github/` ir duotų testų (`puNN/tests/`, `project/tests/`)
nekeisk: dėstytojas mato, jei jie pakeisti.

## Ką daro CI

Po kiekvieno push GitHub **Actions** (`.github/workflows/ci.yml`):

- `ruff check`: jei randa klaidų, paleidimas **raudonas**;
- `pytest`: tik žurnalui, nepadarytos užduotys CI neraudonuoja;
- **taškai**: kiekvienai užduočiai 10/10, kai praeina visi jos testai, ir
  projekto etapų būsena. Lentelė – paleidimo santraukoje (**Summary**).

CI viską vykdo procesoriumi ir nesisiunčia jokių duomenų rinkinių: testai
naudoja mažus tensorius, sukurtus pačiame teste. Žymės paleidimas
raudonas, kol tos užduoties (ar etapo) testai praeina ne visi.

## Kas kur

| Kelias | Kas tai |
|---|---|
| `puNN/` | praktinės užduotys su testais |
| `project/` | semestro projektas (kategorijos, duomenų aprašas, modelis) |
| `notebooks/` | pamokų Colab užrašinės |
| `requirements.txt` | paketai su tiksliomis versijomis |
| `.github/` | CI ir taškų skaičiavimas |

Pamokų failus (`check_setup.py`, `neuron_by_hand.py`, …) kuri šaknyje.
Duomenų rinkinių (`data/`) ir išsaugotų modelių (`*.pt`) į git nekelk:
jie dideli, `.gitignore` juos praleidžia.

---

# Neural Networks and Deep Learning

Your course repository. Every topic and task is described on the course
site: https://programuoki.lt/mokymasis/neural-nets/pradzia

Here you write the lessons' code, the practical tasks `pu01` … `pu09` and
the semester project: an image classifier for 3–5 categories of your choice.

## Getting started

1. Make your own copy: on GitHub **Use this template → Create a new
   repository**, choose **Private**.
2. Clone it (PyCharm: **Clone Repository**, VS Code: **Clone Git
   Repository**, or `git clone`).
3. Python 3.12 (3.10–3.13 work) and the packages in a virtual environment:

   ```
   python -m venv .venv
   .venv\Scripts\activate            (Windows)
   source .venv/bin/activate         (macOS, Linux)
   python -m pip install -r requirements.txt
   ```

4. Check: `python -m pytest pu01` must run the tests (until the task is
   written they fail, which is normal).

No GPU needed: every lesson runs on the processor. Every lesson has a
Google Colab notebook (`notebooks/`): the same code in the browser, with a
free GPU when training takes long.

## Tasks and tests

Each practical task `puNN/` has a `README.md` (the task), the file you
write and the given tests (`puNN/tests/`). One task's tests:
`python -m pytest pu01`. All tests: `python -m pytest`. Code check:
`ruff check .` (`ruff check --fix .` fixes much of it itself).

## Hand-in

You hand a task in with a git tag once all of its tests pass:

```
git tag pu01
git push origin pu01
```

Tags `pu01` … `pu09` are the practical tasks, `p1` … `p3` the semester
project's checkpoints. Fixed something? `git tag -f pu01`, then
`git push -f origin pu01`. Don't change `.github/` or the given tests
(`puNN/tests/`, `project/tests/`): the teacher sees it if they change.

## What CI does

After every push, GitHub **Actions** (`.github/workflows/ci.yml`) runs:

- `ruff check`: if it finds a problem, the run is **red**;
- `pytest`: for the log only, tasks you haven't done yet never turn CI red;
- **points**: 10/10 for each task whose tests all pass, and the state of
  each project checkpoint. The table is in the run's **Summary**.

CI runs everything on the processor and downloads no dataset: the tests
use tiny tensors made in the test itself. A tag's run is red until all
tests of that task (or checkpoint) pass.

## What is where

| Path | What it is |
|---|---|
| `puNN/` | practical tasks with tests |
| `project/` | the semester project (categories, data description, model) |
| `notebooks/` | the lessons' Colab notebooks |
| `requirements.txt` | the packages at exact versions |
| `.github/` | CI and points |

You create the lesson files (`check_setup.py`, `neuron_by_hand.py`, …) in
the root. Don't commit datasets (`data/`) or saved models (`*.pt`): they
are big, and `.gitignore` leaves them out.
