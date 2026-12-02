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
compact CNN, plus a controlled comparison of four class-imbalance strategies — three
seeds each — on a distribution where one class is 79 % of the data.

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
four different imbalance treatments, each repeated over three seeds so the spread
between treatments can be compared against the spread between initialisations.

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
- **Four imbalance strategies** under identical conditions — plain cross-entropy,
  class weighting, balanced resampling, focal loss — each trained under three seeds,
  because the single-seed version could not tell a ranking from a re-initialisation.
- **Ten figures** including confusion matrices, per-class F1 comparisons, and the
  proportional-vs-floored sampling measurement.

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

Expected output (about 12 minutes on a laptop CPU, dominated by the seventeen CNN
training runs):

```
dataset: 13939 wafers  [synthetic surrogate (cached)]
training CNN (baseline) ...
training CNN (augmented) ...
  imbalance variant: plain_ce (seed 0)
  imbalance variant: plain_ce (seed 1)
  imbalance variant: plain_ce (seed 2)
  imbalance variant: class_weight (seed 0)
  imbalance variant: class_weight (seed 1)
  imbalance variant: class_weight (seed 2)
  imbalance variant: balanced_resample (seed 0)
  imbalance variant: balanced_resample (seed 1)
  imbalance variant: balanced_resample (seed 2)
  imbalance variant: focal_loss (seed 0)
  imbalance variant: focal_loss (seed 1)
  imbalance variant: focal_loss (seed 2)

=== S2 summary ===
majority       acc=0.8278  macroF1=0.1006
random_forest  acc=0.9684  macroF1=0.9468
svm_rbf        acc=0.9345  macroF1=0.9251
cnn            acc=0.9823  macroF1=0.9350
augmentation: baseline F1=0.9350 -> augmented F1=0.9319 (-0.30 pts)
imbalance strategies (10 epochs, 3 seeds):
  plain_ce       acc=0.9786±0.0014 F1=0.9172±0.0032 minorityRecall=0.890  valF1@6=0.8692 -> final=0.9040
  class_weight   acc=0.9351±0.0010 F1=0.8889±0.0062 minorityRecall=0.944  valF1@6=0.8694 -> final=0.8843
  balanced_resample acc=0.9603±0.0069 F1=0.9207±0.0071 minorityRecall=0.955  valF1@6=0.9017 -> final=0.9076
  focal_loss     acc=0.9802±0.0007 F1=0.9227±0.0017 minorityRecall=0.896  valF1@6=0.8735 -> final=0.9067
Random vs none:
  cnn            Random->none 16/45   none->Random 7/1731
  random_forest  Random->none 5/45   none->Random 60/1731
  2-class CV: balanced acc=0.9040  (Random recall 0.847, none recall 0.961)
```

`python src/run_all.py --report-only` rewrites `reports/report.md` and figures 10-12
from the committed `reports/results.json` in about a second, so the prose can be
revised without paying for seventeen CNN training runs.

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

Same architecture, same 5 000-wafer subset, four treatments, **10 epochs each, three
seeds each**. Test macro F1 is reported at the old 6-epoch budget as well as at the
end, and every number is a mean ± 1 sample sd over the seeds:

| strategy | macro F1 @6 | macro F1 final | accuracy final | minority recall final |
|---|---|---|---|---|
| plain cross-entropy | 0.8700 ± 0.0161 | 0.9172 ± 0.0032 | **0.9786** ± 0.0014 | 0.890 ± 0.003 |
| class weighting | 0.8665 ± 0.0084 | 0.8889 ± 0.0062 | 0.9351 ± 0.0010 | 0.944 ± 0.006 |
| balanced resampling | **0.9112** ± 0.0206 | 0.9207 ± 0.0071 | 0.9603 ± 0.0069 | **0.955** ± 0.003 |
| focal loss (γ = 2) | 0.8883 ± 0.0250 | **0.9227** ± 0.0017 | 0.9802 ± 0.0007 | 0.896 ± 0.002 |

**What the extra seeds buy is a noise floor, and it changes the story.** The pooled
within-strategy sd of macro F1 is **0.0186 at epoch 6** and **0.0051 at the end** — a
3.7× collapse in dispersion. At epoch 6 the whole between-strategy spread (0.045) is
barely wider than one strategy's own seed spread (0.025), so a single seed at that
budget cannot rank four strategies at all. That, not the mean, is the real argument
for training longer.

- **The old headline does not survive.** The previous version of this section quoted
  balanced resampling's lead collapsing from 7.6 points at epoch 6 to 0.8 at the end.
  With three seeds the lead narrows only from 0.045 to 0.034, and the identity of the
  best strategy changes (`balanced_resample` → `focal_loss`). The dramatic collapse was
  one epoch-6 value sitting 1.1 sd above its own arm's mean. The direction of the old
  finding was right — a 6-epoch ranking is not worth quoting — but its magnitude was a
  single-seed artefact.
- **The top of the table is still not resolved.** `focal_loss` (0.9227) and
  `balanced_resample` (0.9207) differ by 0.0021, which is 0.4× the pooled seed sd. The
  top three sit within 0.0055 of each other, about 1.1× that sd. With three seeds and
  no confidence interval, they are tied.
- **The trade is the claim that survives.** `class_weight` gives up 4.4 points of
  accuracy (0.9786 → 0.9351, 36× the seed sd) to buy 5.4 points of minority recall
  (0.890 → 0.944, 11× the sd). Both differences are far outside the scatter, so this is
  a property of the treatments rather than of an initialisation — and it is the only
  claim in this section that is.
- **Plain cross-entropy still gains the most between the two budgets**: +4.7 points on
  average, and it is the biggest gainer in 2 of 3 seeds. It was not failing — it was
  still in the majority-class basin at epoch 6, because "always say `none`" is an easy
  shortcut to learn and an expensive one to unlearn.

The practical reading: at 10 epochs the four treatments land inside a 0.034 band of
macro F1, which is narrower than the accuracy each of them costs or buys. Choose on
*which error* you can afford — the recall-oriented arms really do convert accuracy into
minority recall — not on macro F1, where the ranking is not resolvable at this sample
size. The caveat: the subset and the resample draw are held fixed across seeds, so only
initialisation and batch order vary; the resampled arm has one fewer variance source
than it really has, and its interval is a lower bound.

### Does the 300-per-class floor matter?

The generator puts a floor of 300 maps under every class, and the Limitations section
justifies it by claiming that proportional sampling "leaves nothing to learn from". That
is measurable, so it is measured: three CNN arms, each 5 000 training maps, 10 epochs,
three seeds, **the same validation set and the same test set**. Only the training class
mix changes.

| arm | training mix | test macro F1 | accuracy |
|---|---|---|---|
| `floored_ce` | 300 per class | **0.9156** ± 0.0054 | **0.9783** ± 0.0011 |
| `proportional_ce` | strict proportionality | 0.3102 ± 0.0065 | 0.8843 ± 0.0013 |
| `proportional_cw` | proportionality + class weights | 0.5649 ± 0.0362 | 0.8930 ± 0.0089 |

| class | training maps, floored | training maps, proportional | recall, plain CE | recall, + class weights |
|---|---|---|---|---|
| `Donut` | 107 | 3 | 0.000 | 0.356 |
| `Near-full` | 109 | 1 | 0.000 | 0.000 |
| `Random` | 121 | 7 | 0.000 | 0.911 |
| `Scratch` | 114 | 11 | 0.000 | 0.304 |
| `Loc` | 108 | 30 | 0.007 | 0.444 |

- **The floor is counting, not modelling.** Macro F1 drops 0.605 — 120× the seed
  scatter — and four of the nine classes fall to *exactly zero* recall. With one to
  eleven examples of a class, no architecture and no loss function can generalise.
- **Accuracy hides all of it.** The proportional arm still scores 0.8843 against
  0.9783: a 9.4-point difference where macro F1 shows 61 points. A constant
  "everything is `none`" predictor already scores 0.8278 on this test set, so the
  proportionally-trained network beats it by 5.6 points. Reporting accuracy on a 96 %
  majority problem will make proportional sampling look fine. It is not fine; it is a
  majority-class detector with a convolutional front end.
- **Re-weighting recovers 42 % of the gap** (0.3102 → 0.5649) at no accuracy cost, so
  the standard first response to imbalance is not useless here. What it recovers is not
  monotone in the count — `Random` returns to 0.911 from 7 maps, `Loc` only to 0.444
  from 30 — but `Near-full` with a single map stays at exactly 0.000. A class needs a
  threshold, not a formula.
- **More data will not fix it.** `Near-full` is 149 of the 664 264 labelled WM-811K
  wafers (0.022 %). Reaching 300 maps of it *by proportional sampling alone* would need
  **1 337 445 wafers** — 2.0× the entire published corpus. The floor is not a shortcut
  around a data-collection problem; it is the only answer to one.

The cost is that both arms are scored on a *floored* test set, so neither accuracy is
what a model would reach on a real proportional wafer stream. See
[`fig13_proportional_sampling.png`](./figures/fig13_proportional_sampling.png).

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
| D4 augmentation: validation curves and per-class test F1 | Imbalance strategies, mean ± 1 sd over three seeds, and where each one plateaus |
| ![Random vs none](./figures/fig12_random_vs_none.png) | ![Per-class F1](./figures/fig09_per_class_f1.png) |
| **`Random` vs `none`**: the ratio distributions overlap, and separability collapses to chance inside the overlap | Per-class F1: handcrafted features vs CNN |
| ![Proportional vs floored](./figures/fig13_proportional_sampling.png) | |
| Proportional vs floored training data: per-class recall, and the class mix that causes it | |

The full set (10 figures) is in [`figures/`](./figures).

## Repository layout

```
src/
  wafer_synth.py     schema-compatible generator with four noise sources
  data.py            WM-811K loader + surrogate fallback, fixed-grid resampling
  features.py        43 handcrafted descriptors
  models.py          majority / RF / SVM baselines, WaferCNN, focal loss
  run_all.py         EDA, model comparison, imbalance sweep, 10 figures, report
figures/             generated .png files
reports/             report.md and results.json
```

## Limitations

- **The data is synthetic.** However much noise is added, the nine patterns come
  from explicit geometric primitives rather than a real process excursion. Absolute
  scores here are not comparable to scores on the full WM-811K.
- **The class balance is more balanced than the published one, and that is now
  measured rather than asserted.** Proportional sampling would give 3 `Donut` and 1
  `Near-full` maps per 5 000, and the measured cost is 0.605 of macro F1 — while
  accuracy barely moves, which is exactly why the claim needed measuring. The
  300-per-class floor is a modelling decision; set `min_per_class=0` in
  `wafer_synth.generate` for strict proportionality. Both arms are scored on a floored
  test set, so neither number transfers to a production wafer stream.
- **Augmentation is measured, and it does not help.** D4 rotation/flip is applied and
  benchmarked, and the network is too small for it to matter. Published WM-811K
  baselines use mixup and much larger backbones; this one is deliberately small so the
  whole study runs in about twelve minutes on a CPU.
- **Three seeds is a standard deviation, not a confidence interval.** The imbalance
  sweep now repeats every treatment over three initialisations, which is enough to
  show that the top of the table is tied and that the accuracy/recall trade is real.
  It is not enough for a significance test, so no p-value is quoted anywhere. The
  subset and the resample draw are also held fixed across seeds, so the resampled arm
  carries one fewer variance source than it really has.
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
