"""Handcrafted wafer-map features.

The feature set follows the "shape descriptor" family used in the WM-811K
literature (Wu et al. 2015; Kang & Kang 2021): die counts, radial and angular
failure profiles, spatial moments and connected-component statistics.  These
features are what a Random-Forest / SVM baseline needs to be competitive with a
small CNN, and they make the failure patterns interpretable.
"""

from __future__ import annotations

from typing import List

import numpy as np

FEATURE_NAMES: List[str] = []


def _add(name: str) -> str:
    FEATURE_NAMES.append(name)
    return name


def _components(fail: np.ndarray) -> List[int]:
    """Sizes of 4-connected failure clusters (iterative flood fill)."""
    seen = np.zeros_like(fail, dtype=bool)
    sizes: List[int] = []
    h, w = fail.shape
    for i in range(h):
        for j in range(w):
            if fail[i, j] and not seen[i, j]:
                stack = [(i, j)]
                seen[i, j] = True
                size = 0
                while stack:
                    y, x = stack.pop()
                    size += 1
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and fail[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
                sizes.append(size)
    return sizes


def extract_one(wafer: np.ndarray, n_radial: int = 8, n_angular: int = 12) -> np.ndarray:
    """Feature vector for a single wafer map (0 = outside, 1 = pass, 2 = fail)."""
    inside = wafer > 0
    fail = wafer == 2
    n_die = int(inside.sum())
    n_fail = int(fail.sum())

    size = wafer.shape[0]
    c = (size - 1) / 2
    yy, xx = np.mgrid[0:size, 0:size]
    dy, dx = yy - c, xx - c
    r = np.hypot(dy, dx) / (size / 2)
    theta = (np.arctan2(dy, dx) + np.pi) / (2 * np.pi)

    feats: List[float] = []
    feats.append(n_die)
    feats.append(n_fail)
    feats.append(n_fail / max(n_die, 1))

    # radial failure profile
    edges = np.linspace(0, 1.0, n_radial + 1)
    radial = []
    for k in range(n_radial):
        band = inside & (r >= edges[k]) & (r < edges[k + 1])
        radial.append(fail[band].mean() if band.any() else 0.0)
    feats.extend(radial)
    feats.append(float(np.dot(radial, np.arange(n_radial)) / max(sum(radial), 1e-6)))

    # angular failure profile
    aedges = np.linspace(0, 1.0, n_angular + 1)
    angular = []
    for k in range(n_angular):
        band = inside & (theta >= aedges[k]) & (theta < aedges[k + 1])
        angular.append(fail[band].mean() if band.any() else 0.0)
    feats.extend(angular)
    feats.append(float(np.std(angular)))
    feats.append(float(np.max(angular)))

    # spatial moments of the failure distribution
    if n_fail > 0:
        ry = (dy[fail]).mean() / (size / 2)
        rx = (dx[fail]).mean() / (size / 2)
        feats.extend([ry, rx, float(np.hypot(ry, rx))])
        feats.append(float(r[fail].mean()))
        feats.append(float(r[fail].std()))
        feats.append(float(r[fail].max()))
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # regional densities: centre, middle, edge
    for lo, hi in ((0.0, 0.3), (0.3, 0.7), (0.7, 1.01)):
        band = inside & (r >= lo) & (r < hi)
        feats.append(fail[band].mean() if band.any() else 0.0)

    # symmetry of the failure map
    feats.append(float(np.mean(fail == fail[::-1, :])))
    feats.append(float(np.mean(fail == fail[:, ::-1])))
    feats.append(float(np.mean(fail == fail.T)))

    # connected components
    sizes = _components(fail)
    feats.append(len(sizes))
    feats.append(max(sizes) / max(n_fail, 1) if sizes else 0.0)
    feats.append(float(np.std(sizes)) if len(sizes) > 1 else 0.0)

    # row / column occupancy - captures scratches and edge arcs
    feats.append(float((fail.sum(axis=1) > 0).mean()))
    feats.append(float((fail.sum(axis=0) > 0).mean()))

    return np.asarray(feats, dtype=np.float32)


def extract_all(maps: List[np.ndarray]) -> np.ndarray:
    return np.vstack([extract_one(m) for m in maps])


def feature_names(n_radial: int = 8, n_angular: int = 12) -> List[str]:
    names = ["n_die", "n_fail", "fail_ratio"]
    names += [f"radial_{i}" for i in range(n_radial)]
    names += ["radial_weighted_mean"]
    names += [f"angular_{i}" for i in range(n_angular)]
    names += ["angular_std", "angular_max"]
    names += ["centroid_y", "centroid_x", "centroid_dist",
              "fail_radius_mean", "fail_radius_std", "fail_radius_max"]
    names += ["density_centre", "density_middle", "density_edge"]
    names += ["sym_vertical", "sym_horizontal", "sym_transpose"]
    names += ["n_components", "largest_component_frac", "component_size_std"]
    names += ["row_occupancy", "col_occupancy"]
    return names
