"""Synthetic wafer-map generator with WM-811K-compatible schema.

Why a generator?
----------------
The real WM-811K archive (811,457 wafer maps, ~214 MB) is distributed through
Kaggle, which requires an authenticated account.  Rather than committing a
data set we cannot redistribute, this module reproduces the *structure* of the
benchmark:

* the same nine failure classes (``Center``, ``Donut``, ``Edge-Loc``,
  ``Edge-Ring``, ``Loc``, ``Near-full``, ``Random``, ``Scratch``, ``none``);
* the same class proportions as the published data set (Wu, Jang & Chen, 2015);
* the same three-valued map encoding (0 = outside the wafer, 1 = pass die,
  2 = fail die) and the same column layout (``waferMap``, ``dieSize``,
  ``lotName``, ``waferIndex``, ``trainTestLabel``).

If you drop the real ``LSWMD.pkl`` into ``data/raw/`` the loader in
:mod:`data` picks it up automatically and nothing else changes - the feature
extractor, the models and the report all work on either source.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
           "Near-full", "Random", "Scratch", "none"]

# Published class counts for the 172,950 labelled wafers of WM-811K
# (Wu, Jang & Chen, IEEE Trans. Semiconductor Manufacturing 28(1), 2015).
PUBLISHED_COUNTS: Dict[str, int] = {
    "Center": 4294, "Donut": 555, "Edge-Loc": 5189, "Edge-Ring": 9681,
    "Loc": 3593, "Near-full": 149, "Random": 866, "Scratch": 1193,
    "none": 638744,
}


def _wafer_mask(shape: int) -> np.ndarray:
    """Boolean mask of dies that lie on the round wafer."""
    yy, xx = np.mgrid[0:shape, 0:shape]
    c = (shape - 1) / 2
    r = np.hypot(yy - c, xx - c) / (shape / 2)
    return r <= 1.0, r


def _blob(rng, shape, cy, cx, sigma):
    yy, xx = np.mgrid[0:shape, 0:shape]
    return np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2)))


def _smooth_field(rng, shape: int, sigma: float = 3.0) -> np.ndarray:
    """Spatially correlated random field in [0, 1] (defect clustering)."""
    from scipy.ndimage import gaussian_filter
    raw = rng.random((shape, shape))
    sm = gaussian_filter(raw, sigma=sigma, mode="wrap")
    lo, hi = sm.min(), sm.max()
    return (sm - lo) / max(hi - lo, 1e-9)


def _rotate(rng, m: np.ndarray) -> np.ndarray:
    """Random 4-fold rotation plus optional mirror (wafer maps have no frame)."""
    k = int(rng.integers(0, 4))
    out = np.rot90(m, k)
    if rng.random() < 0.5:
        out = np.fliplr(out)
    return np.ascontiguousarray(out)


#: per-die random failure probability outside the pattern (real maps are never clean)
BACKGROUND_RATE = 0.012
#: probability that a pattern die is actually replaced by background behaviour
PATTERN_DROPOUT = 0.18
#: fraction of maps that carry a second, weaker pattern from another class
MIX_RATE = 0.10

#: classes that are genuinely confusable in WM-811K
CONFUSABLE = {
    "Center": ["Loc", "Donut"],
    "Loc": ["Center", "Edge-Loc"],
    "Edge-Loc": ["Edge-Ring", "Loc"],
    "Edge-Ring": ["Edge-Loc", "Donut"],
    "Donut": ["Edge-Ring", "Center"],
    "Scratch": ["Loc", "Random"],
    "Random": ["Scratch", "none"],
    "Near-full": ["Random"],
    "none": ["Random"],
}


def _pattern(cls: str, rng: np.random.Generator, shape: int) -> np.ndarray:
    """Failure-probability field for one failure class."""
    inside, r = _wafer_mask(shape)
    c = (shape - 1) / 2
    rr = shape * 0.5
    prob = np.zeros((shape, shape))

    if cls == "Center":
        prob += 0.95 * _blob(rng, shape, c + rng.normal(0, 0.8),
                             c + rng.normal(0, 0.8), rng.uniform(2.0, 3.5))
    elif cls == "Donut":
        rad = rr * rng.uniform(0.45, 0.6)
        ring = np.exp(-((r * rr - rad) ** 2) / (2 * rng.uniform(2.0, 3.5) ** 2))
        prob += 0.9 * ring
    elif cls == "Edge-Ring":
        rad = rr * rng.uniform(0.85, 0.95)
        ring = np.exp(-((r * rr - rad) ** 2) / (2 * rng.uniform(1.5, 2.5) ** 2))
        prob += 0.95 * ring
    elif cls == "Edge-Loc":
        ang = rng.uniform(0, 2 * np.pi)
        width = rng.uniform(0.5, 1.1)
        yy, xx = np.mgrid[0:shape, 0:shape]
        theta = np.arctan2(yy - c, xx - c)
        dtheta = np.abs(np.angle(np.exp(1j * (theta - ang))))
        prob += 0.95 * (dtheta < width) * (r > 0.75)
    elif cls == "Loc":
        ang = rng.uniform(0, 2 * np.pi)
        rad = rr * rng.uniform(0.25, 0.65)
        cy, cx = c + rad * np.sin(ang), c + rad * np.cos(ang)
        prob += 0.95 * _blob(rng, shape, cy, cx, rng.uniform(1.8, 3.0))
    elif cls == "Near-full":
        prob += rng.uniform(0.85, 0.97) * np.ones((shape, shape))
    elif cls == "Random":
        prob += rng.uniform(0.05, 0.25) * np.ones((shape, shape))
    elif cls == "Scratch":
        ang = rng.uniform(0, np.pi)
        yy, xx = np.mgrid[0:shape, 0:shape]
        dist = np.abs((yy - c) * np.cos(ang) - (xx - c) * np.sin(ang))
        prob += 0.95 * np.exp(-(dist ** 2) / (2 * rng.uniform(0.6, 1.2) ** 2))
    elif cls == "none":
        pass
    else:
        raise ValueError(f"unknown class {cls!r}")
    return np.clip(prob, 0, 1)


def make_wafer(cls: str, rng: np.random.Generator, shape: int = 40) -> np.ndarray:
    """Generate one wafer map of the requested failure class.

    A deterministic pattern would be trivially separable - a random forest scores
    100 % on it, which measures nothing.  Real WM-811K maps are much messier, so
    the generator layers four sources of difficulty on top of the geometry:

    1. **background failures** - every die has a ~1.2 % chance of failing
       regardless of the pattern, so even ``none`` wafers are not perfectly clean;
    2. **pattern dropout** - 18 % of pattern dies behave like background, which
       breaks the crisp geometric shapes;
    3. **clustering** - the failure probability is modulated by a smoothed random
       field, so defects arrive in clumps rather than independently;
    4. **mixing** - 10 % of maps carry a second, weaker pattern drawn from a
       genuinely confusable class, which is what creates the irreducible error
       in the confusion matrix.

    The maps are then randomly rotated and mirrored, because a wafer map has no
    canonical orientation.
    """
    inside, _ = _wafer_mask(shape)

    prob = _pattern(cls, rng, shape)

    # a fraction of the map is explained by a second, confusable pattern
    if rng.random() < MIX_RATE:
        other = rng.choice(CONFUSABLE[cls])
        prob = np.maximum(prob, rng.uniform(0.35, 0.6) * _pattern(other, rng, shape))

    # dropout: dilute the pattern toward the background rate
    strength = rng.uniform(0.72, 1.0)
    prob = prob * strength
    prob = np.where(prob > 0.02, prob * (1.0 - PATTERN_DROPOUT) + PATTERN_DROPOUT * BACKGROUND_RATE, prob)

    # clustering: modulate by a smooth random field
    field = _smooth_field(rng, shape, sigma=rng.uniform(2.5, 5.0))
    prob = prob * (0.75 + 0.5 * field)

    # independent background failures everywhere on the wafer
    prob = prob + BACKGROUND_RATE * (0.5 + field)

    prob = np.clip(prob, 0, 0.97)
    fails = rng.random((shape, shape)) < prob
    wafer = np.where(inside, 1, 0).astype(np.uint8)
    wafer[inside & fails] = 2
    return _rotate(rng, wafer)


def generate(n_total: int = 12000, shape: int = 40, seed: int = 0,
             min_per_class: int = 300) -> Tuple[List[np.ndarray], List[str]]:
    """Generate a set that mirrors the published proportions, with a floor.

    Proportional sampling alone would give ``Donut`` ten maps and ``Near-full``
    three, which is not enough for any classifier to learn from - and the real
    WM-811K only has 555 ``Donut`` maps to begin with.  ``min_per_class`` puts a
    floor under the rare classes so the study is meaningful; the resulting class
    balance is therefore *more* balanced than the published one, and the report
    says so.

    ``min_per_class=0`` gives strict proportionality.  The floor that remains is
    1, not 0, so that no class vanishes entirely and downstream stratified
    splits keep working - the earlier version hard-coded 12 here, which made the
    "strict" setting quietly non-proportional (``Donut`` and ``Near-full`` both
    came out at 12 instead of 10 and 3).
    """
    rng = np.random.default_rng(seed)
    total_published = sum(PUBLISHED_COUNTS.values())
    maps: List[np.ndarray] = []
    labels: List[str] = []
    for cls, count in PUBLISHED_COUNTS.items():
        n_cls = int(round(n_total * count / total_published))
        n_cls = max(min_per_class, n_cls, 1)
        for _ in range(n_cls):
            maps.append(make_wafer(cls, rng, shape))
            labels.append(cls)
    return maps, labels
