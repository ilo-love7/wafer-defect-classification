# Wafer-Map Defect-Pattern Classification (WM-811K protocol)

<p align="center">
  <b>English</b> · <a href="./README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/dataset-WM--811K%20protocol-1f6feb" alt="dataset">
  <img src="https://img.shields.io/badge/classes-9-c8553d" alt="classes">
  <img src="https://img.shields.io/badge/macro%20F1-0.947-4a8c5c" alt="score">
  <img src="https://img.shields.io/badge/license-MIT-8a8f96" alt="license">
</p>

Nine-class wafer-map failure-pattern recognition: handcrafted descriptors against a
compact CNN, plus a controlled comparison of four class-imbalance strategies on a
distribution where one class is 79 % of the data.

---

## Table of contents

- [Why this exists](#why-this-exists)
- [What it does](#what-it-does)
- [Install](#install)
- [Quick start](#quick-start)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)

---

## Why this exists

Wafer-map classification papers report accuracy. Accuracy is the wrong headline
number when `none` is 97.9 % of the labelled WM-811K wafers: a model that predicts
`none` unconditionally scores 97.9 % and knows nothing.

This repository reports **macro F1 and per-class recall alongside accuracy**, and
then runs the experiment that matters: the same CNN, same data, same epochs, under
four different imbalance treatments. The gap between plain cross-entropy and
balanced resampling is the actual finding.

A second, subtler point: the data here is a **surrogate**, and getting it to be
usefully hard took deliberate work. A deterministic geometric generator produces
maps that a random forest classifies at 100 % — which measures nothing. The
generator therefore layers four independent noise sources on top of the geometry,
and the resulting 0.947 macro F1 is in the same range as published results on the
real archive.

## What it does

- **Schema-compatible surrogate**: same nine classes, same 0/1/2 map encoding,
  same column layout (`waferMap`, `dieSize`, `lotName`, `waferIndex`,
  `trainTestLabel`). Drop the real `LSWMD.pkl` into `data/raw/` and the whole
  pipeline switches over with no code change.
- **43 handcrafted descriptors**: radial and angular failure profiles, centroid
  displacement, symmetry, connected-component statistics, row/column occupancy.
- **Three classical baselines**: majority class, random forest, RBF-SVM.
- **A compact 3-channel CNN**: 40×40 input, ~120 k parameters, trains in minutes
  on a laptop CPU.
- **Four imbalance strategies** under identical conditions: plain cross-entropy,
  class weighting, balanced resampling, focal loss.
- **Nine figures** including confusion matrices and per-class F1 comparisons.

## Install

```bash
git clone https://github.com/ilo-love7/wafer-defect-classification.git
cd wafer-defect-classification
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`torch` is only needed for the CNN; the classical baselines run without it.

## Quick start

```bash
python src/run_all.py
```

Expected output (about 5 minutes on a laptop CPU):

```
dataset: 13939 wafers  [synthetic surrogate]

=== S2 summary ===
majority       acc=0.8278  macroF1=0.1006
random_forest  acc=0.9684  macroF1=0.9468
svm_rbf        acc=0.9345  macroF1=0.9251
cnn            acc=0.9823  macroF1=0.9350
imbalance strategies:
  plain_ce          acc=0.9555 F1=0.7771 minorityRecall=0.744
  class_weight      acc=0.9321 F1=0.8691 minorityRecall=0.917
  balanced_resample acc=0.9450 F1=0.9094 minorityRecall=0.958
  focal_loss        acc=0.9684 F1=0.8641 minorityRecall=0.822
```

## Results

### Class distribution

| class | wafers | share |
|---|---|---|
| Center | 300 | 2.15 % |
| Donut | 300 | 2.15 % |
| Edge-Loc | 300 | 2.15 % |
| Edge-Ring | 300 | 2.15 % |
| Loc | 300 | 2.15 % |
| Near-full | 300 | 2.15 % |
| Random | 300 | 2.15 % |
| Scratch | 300 | 2.15 % |
| none | 11 539 | 82.78 % |
| **total** | **13 939** | 100 % |

### Model comparison

| model | accuracy | macro F1 | weighted F1 |
|---|---|---|---|
| majority (always `none`) | 0.8278 | 0.1006 | 0.7499 |
| random forest (43 descriptors) | 0.9684 | **0.9468** | 0.9741 |
| SVM-RBF (43 descriptors) | 0.9345 | 0.9251 | 0.9525 |
| CNN (40×40×3) | **0.9823** | 0.9350 | 0.9816 |

The CNN wins on accuracy and weighted F1 but **loses to the random forest on
macro F1** — it is better at the dominant class and worse at the rare ones. That
inversion is exactly what accuracy hides.

### Per-class performance

| class | support | RF F1 | CNN F1 |
|---|---|---|---|
| Center | 45 | 1.000 | 0.915 |
| Donut | 45 | 1.000 | 0.978 |
| Edge-Loc | 45 | 1.000 | 0.953 |
| Edge-Ring | 45 | 1.000 | 0.968 |
| Loc | 45 | 0.989 | 0.902 |
| Near-full | 45 | 1.000 | 1.000 |
| **Random** | 45 | **0.552** | **0.716** |
| Scratch | 45 | 1.000 | 0.989 |
| none | 1731 | 0.981 | 0.993 |

`Random` is the only class either model struggles with, and that is by design: a
random-failure map is statistically similar to the background noise floor, so it is
the class where the task becomes genuinely ambiguous. Both models land in the
0.55–0.72 F1 range there, which is the irreducible error the generator was built to
produce.

### Class-imbalance strategies

Same architecture, same 5 000-wafer subset, 6 epochs each:

| strategy | accuracy | macro F1 | minority-class recall |
|---|---|---|---|
| plain cross-entropy | 0.9555 | 0.7771 | 0.744 |
| class weighting | 0.9321 | 0.8691 | 0.917 |
| balanced resampling | 0.9450 | **0.9094** | **0.958** |
| focal loss (γ = 2) | **0.9684** | 0.8641 | 0.822 |

Plain cross-entropy has the second-highest accuracy and the **worst** macro F1:
it buys accuracy by ignoring rare classes. Balanced resampling gives up 1.05 points
of accuracy for **+13.2 points of macro F1 and +21.4 points of minority recall** —
a trade any fab would take, because a missed `Scratch` signature is a scrapped lot.

Focal loss underperforms resampling here. That is a real result, not a bug: with
only 6 epochs on 5 000 samples, the focal term mostly down-weights easy examples
without giving the rare classes enough repeated exposure to learn from.

### Most informative descriptors

| feature | importance |
|---|---|
| `fail_radius_mean` | 0.0753 |
| `density_edge` | 0.0626 |
| `radial_weighted_mean` | 0.0624 |
| `centroid_dist` | 0.0563 |
| `fail_ratio` | 0.0509 |
| `density_middle` | 0.0478 |

The top six are all *where* the failures are, not *how many* — consistent with the
fact that the classes are defined by spatial pattern, not by yield.

### Figures

| | |
|---|---|
| ![One example per class](./figures/fig02_examples.png) | ![Class distribution](./figures/fig01_class_distribution.png) |
| One surrogate wafer per failure class | Class distribution: the 79 % `none` problem |
| ![Random forest confusion matrix](./figures/fig04_confusion_rf.png) | ![CNN confusion matrix](./figures/fig06_confusion_cnn.png) |
| Random forest confusion matrix | CNN confusion matrix |

The full set (9 figures) is in [`figures/`](./figures).

## Repository layout

```
src/
  wafer_synth.py     schema-compatible generator with four noise sources
  data.py            WM-811K loader + surrogate fallback, fixed-grid resampling
  features.py        43 handcrafted descriptors
  models.py          majority / RF / SVM baselines, WaferCNN, focal loss
  run_all.py         EDA, model comparison, imbalance sweep, 9 figures, report
figures/             generated .png files
reports/             report.md and results.json
```

## Limitations

- **The data is synthetic.** However much noise is added, the nine patterns come
  from explicit geometric primitives rather than a real process excursion. Absolute
  scores here are not comparable to scores on the full WM-811K.
- **The class balance is more balanced than the published one.** Proportional
  sampling would give 10 `Donut` maps and 3 `Near-full` out of 12 000, which no
  classifier can learn from. The 300-per-class floor is a modelling decision; set
  `min_per_class=0` in `wafer_synth.generate` for strict proportionality.
- **No augmentation.** Published CNN baselines use rotation, flip, mixup and much
  larger networks. This one is deliberately small so the whole study runs in about
  five minutes on a CPU.
- **The 5 000-wafer imbalance sweep uses 6 epochs**, so the four strategies are
  compared under a fixed compute budget rather than at convergence. A longer run
  would probably narrow the gap between focal loss and resampling.
- **`Random` vs `none` is the hard boundary** and dominates the error. Any
  production system would need a separate anomaly detector for that pair rather
  than a nine-way classifier.

## Contributing

Issues and pull requests are welcome. Two rules:

1. **Report macro F1, never accuracy alone.** The majority baseline scores 0.83
   accuracy while having a macro F1 of 0.10.
2. **If you change the generator, re-run everything.** The noise level determines
   the difficulty, and therefore every number in this README.

## License

MIT. See [LICENSE](./LICENSE).
