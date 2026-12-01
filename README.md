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

Expected output (about 7 minutes on a laptop CPU, dominated by the nine CNN training
runs):

```
dataset: 13939 wafers  [synthetic surrogate (cached)]
training CNN (baseline) ...
training CNN (augmented) ...
  imbalance variant: plain_ce
  imbalance variant: class_weight
  imbalance variant: balanced_resample
  imbalance variant: focal_loss

=== S2 summary ===
majority       acc=0.8278  macroF1=0.1006
random_forest  acc=0.9684  macroF1=0.9468
svm_rbf        acc=0.9345  macroF1=0.9251
cnn            acc=0.9823  macroF1=0.9350
augmentation: baseline F1=0.9350 -> augmented F1=0.9319 (-0.30 pts)
imbalance strategies (10 epochs):
  plain_ce       acc=0.9794 F1=0.9189 minorityRecall=0.886  valF1@6=0.8708 -> final=0.9136
  class_weight   acc=0.9340 F1=0.8818 minorityRecall=0.936  valF1@6=0.8706 -> final=0.8857
  balanced_resample acc=0.9680 F1=0.9274 minorityRecall=0.953  valF1@6=0.9087 -> final=0.9153
  focal_loss     acc=0.9809 F1=0.9246 minorityRecall=0.897  valF1@6=0.8610 -> final=0.9076
Random vs none:
  cnn            Random->none 16/45   none->Random 7/1731
  random_forest  Random->none 5/45   none->Random 60/1731
  2-class CV: balanced acc=0.9040  (Random recall 0.847, none recall 0.961)
```

`python src/run_all.py --report-only` rewrites `reports/report.md` and figures 10-12
from the committed `reports/results.json` in about a second, so the prose can be
revised without paying for nine CNN training runs.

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
0.55–0.72 F1 range there. That used to be *asserted* as the irreducible error; the
[`Random` vs `none`](#random-vs-none-a-model-problem-or-a-data-problem) section below
now measures it and shows the ambiguity sits at chance level, not merely low.

### Class-imbalance strategies

Same architecture, same 5 000-wafer subset, four treatments, **10 epochs each**. Test
macro F1 is reported at the old 6-epoch budget as well as at the end, because the
change between the two is the actual finding:

| strategy | macro F1 @6 | macro F1 final | accuracy final | minority recall final |
|---|---|---|---|---|
| plain cross-entropy | 0.8577 | 0.9189 | **0.9794** | 0.886 |
| class weighting | 0.8694 | 0.8818 | 0.9340 | 0.936 |
| balanced resampling | **0.9340** | **0.9274** | 0.9680 | **0.953** |
| focal loss (γ = 2) | 0.8840 | 0.9246 | 0.9809 | 0.897 |

An earlier version of this repo compared the four at **6 epochs** and concluded that
re-weighting and focal loss "trade a little accuracy for a large gain in minority
recall". Running the same four to 10 epochs shows that conclusion was an artefact of
the compute budget:

- **Plain cross-entropy gains the most of any strategy**: +6.1 points of macro F1
  between epoch 6 and the end (0.8577 → 0.9189). It was not failing — it was still
  sitting in the majority-class basin, because "always say `none`" is an easy shortcut
  to learn and an expensive one to unlearn.
- **The margin collapses.** Balanced resampling leads by 7.6 points at epoch 6 and by
  0.8 points at the end. Best and worst move from 0.076 apart to 0.046 apart, and the
  ranking of the middle two strategies flips.
- Balanced resampling actually *loses* macro F1 between the two budgets (0.9340 →
  0.9274): past epoch 6 it starts fitting the replicated minority samples.

The honest headline is less exciting than the old one but it is the one the experiment
supports: **on this data set, training long enough matters far more than which
imbalance treatment you pick.** Every configuration here is a single seed, so the
residual 0.046 spread should be read as noise, not as a ranking.

### Data augmentation

Wafer maps have no preferred orientation, so the eight elements of the dihedral group
D4 — four rotations times an optional mirror — are **label-preserving for every class
in this taxonomy**. `Edge-Loc` means "localised at the edge", not "at three o'clock",
so rotating a map does not change its label.

D4 is also the *only* safe family here. A 5-pixel translation turns a `Center` map into
a `Loc` map, and a 30-degree rotation destroys the axis-aligned `Edge-Ring` geometry —
either would teach the network a false invariance and force it to unlearn the very
feature that defines the class. Integer rotations and flips need no interpolation, so
the die codes stay exactly {0, 1, 2}.

| run | accuracy | macro F1 | seconds |
|---|---|---|---|
| baseline | 0.9823 | **0.9350** | 80 |
| D4-augmented | 0.9818 | 0.9319 | 75 |

**Augmentation does not help here** — macro F1 moves −0.30 points, with 4 classes
improving and 4 regressing. That is inside single-seed noise, so the result is "it does
not hurt", not "it helps".

This is worth stating plainly because the limitation it replaces read as though
augmentation were an obvious win. At 9.7 k training maps with a 120 k-parameter
network, this model is **capacity-limited, not data-limited**: it already saturates the
training distribution, so more views of the same maps buy little. Augmentation pays off
when the network is large enough to overfit — the regime the published WM-811K
baselines operate in and this one deliberately does not.

### `Random` vs `none`: a model problem or a data problem?

Almost all of the remaining nine-way error is one pair. Counts from the test split:

| model | `Random` called `none` | `none` called `Random` |
|---|---|---|
| CNN | 16 / 45 | 7 / 1731 |
| random forest | 5 / 45 | 60 / 1731 |

The die failure ratio is the feature that ought to separate them, and the two
distributions overlap:

| class | median | 5th pct | 95th pct | 99th pct | max |
|---|---|---|---|---|---|
| `Random` | 0.117 | 0.055 | 0.196 | — | — |
| `none` | 0.013 | — | 0.062 | 0.097 | 0.139 |

6.2 % of `none` wafers sit above the 5th percentile of `Random`, and 33.7 % of
`Random` wafers sit below the 99th percentile of `none`.

A classifier shown **only** these two classes, on the same handcrafted features,
5-fold cross-validated over all 300 `Random` maps and 3 000 `none` maps, reaches
**0.904 balanced accuracy** — which sounds like the pair *is* separable. It is not:

| failure ratio | n `Random` | n `none` | `Random` recall | `none` recall | balanced accuracy |
|---|---|---|---|---|---|
| 0.04 – 0.06 | 25 | 97 | 0.160 | 0.887 | 0.523 |
| 0.06 – 0.08 | 38 | 101 | 0.526 | 0.574 | 0.550 |
| 0.08 – 0.12 | 93 | 66 | 0.925 | 0.136 | 0.531 |

Every band where the two classes actually coexist sits at **chance** (0.52–0.55). The
0.904 headline is bought almost entirely by the `ratio < 0.04` region, where every
wafer is `none` and there is nothing to get wrong.

The recall columns are the diagnosis: in two of the three bands one class is called
almost perfectly and the other almost never, and the direction flips between 0.06 and
0.08. That is a one-dimensional threshold, not a classifier. The handcrafted features
include spatial and clustering descriptors and they buy nothing — a 5 % clustered
background excursion and a 5 % scattered excursion are, at 40×40 resolution with a
handful of failing dies, the same picture. The label depends on the *cause*, which is
not in the image.

So the nine-way model's `Random` F1 of 0.716 is **not a capacity problem**. More
layers, more data or a bigger network would not move that ceiling; a different
instrument — an anomaly detector, or the process-metadata channels WM-811K does not
carry — is what would.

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
| ![D4 augmentation](./figures/fig10_augmentation.png) | ![Imbalance convergence](./figures/fig11_imbalance_convergence.png) |
| D4 augmentation: validation curves and per-class test F1 | Imbalance strategies and where each one plateaus |
| ![Random vs none](./figures/fig12_random_vs_none.png) | ![Per-class F1](./figures/fig09_per_class_f1.png) |
| **`Random` vs `none`**: the ratio distributions overlap, and separability collapses to chance inside the overlap | Per-class F1: handcrafted features vs CNN |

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
- **Augmentation is measured, and it does not help.** D4 rotation/flip is applied and
  benchmarked, and the network is too small for it to matter. Published WM-811K
  baselines use mixup and much larger backbones; this one is deliberately small so the
  whole study runs in about seven minutes on a CPU.
- **The imbalance sweep is one seed per strategy.** It is long enough now (10 epochs,
  up from 6) that the four curves plateau, but the residual 0.046 macro-F1 spread is
  still a single sample. Three seeds per configuration is the obvious next step.
- **`Random` vs `none` is not a modelling problem, and no model fixes it.** Section
  "`Random` vs `none`" measures the ceiling: inside the failure-ratio overlap the two
  classes are separable at chance level only, because the label depends on the cause of
  the excursion, not on the picture.

## Contributing

Issues and pull requests are welcome. Two rules:

1. **Report macro F1, never accuracy alone.** The majority baseline scores 0.83
   accuracy while having a macro F1 of 0.10.
2. **If you change the generator, re-run everything.** The noise level determines
   the difficulty, and therefore every number in this README.

## License

MIT. See [LICENSE](./LICENSE).
