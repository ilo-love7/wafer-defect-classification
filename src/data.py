"""Dataset loading for WM-811K (real) or the synthetic stand-in.

The loader is deliberately format-compatible with the official ``LSWMD.pkl``:
a pickled DataFrame with the columns ``waferMap``, ``dieSize``, ``lotName``,
``waferIndex`` and ``trainTestLabel``, where ``trainTestLabel`` holds a list of
one-element dictionaries such as ``[{'failureType': 'Center'}]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from wafer_synth import CLASSES, generate

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


@dataclass
class WaferDataset:
    maps: List[np.ndarray]
    labels: List[str]
    source: str

    def __len__(self) -> int:
        return len(self.maps)

    def as_arrays(self, size: int = 40) -> Tuple[np.ndarray, np.ndarray]:
        """Resample every map onto a fixed grid and encode labels as integers."""
        out = np.zeros((len(self.maps), size, size), dtype=np.uint8)
        for i, m in enumerate(self.maps):
            out[i] = resize_map(m, size)
        y = np.array([CLASSES.index(l) for l in self.labels], dtype=np.int64)
        return out, y


def resize_map(m: np.ndarray, size: int) -> np.ndarray:
    """Nearest-neighbour resample of a wafer map onto a ``size x size`` grid."""
    if m.shape == (size, size):
        return m.astype(np.uint8)
    idx = (np.arange(size) * m.shape[0] / size).astype(int)
    idx = np.clip(idx, 0, m.shape[0] - 1)
    return m[np.ix_(idx, idx)].astype(np.uint8)


def _label_from_cell(cell) -> str:
    """Extract the class string from WM-811K's nested label structure."""
    if isinstance(cell, np.ndarray):
        cell = cell.tolist()
    if isinstance(cell, (list, tuple)):
        if not cell:
            return "none"
        cell = cell[0]
    if isinstance(cell, dict):
        return str(cell.get("failureType", "none"))
    return str(cell)


def load_real(path: Path) -> WaferDataset:
    df = pd.read_pickle(path)
    maps: List[np.ndarray] = []
    labels: List[str] = []
    for _, row in df.iterrows():
        lab = _label_from_cell(row["trainTestLabel"])
        if lab not in CLASSES:
            continue
        m = np.asarray(row["waferMap"])
        if m.ndim != 2 or m.size == 0:
            continue
        maps.append(m.astype(np.uint8))
        labels.append(lab)
    return WaferDataset(maps, labels, source=f"real WM-811K ({path.name})")


def load(n_synthetic: int = 12000, force: bool = False) -> WaferDataset:
    """Load the real data set when present, otherwise build the surrogate."""
    real = RAW / "LSWMD.pkl"
    if real.exists():
        return load_real(real)

    cache = PROCESSED / f"synthetic_{n_synthetic}.npz"
    if cache.exists() and not force:
        d = np.load(cache, allow_pickle=True)
        raw = d["maps"]
        # the cache is a stacked uint8 array, but tolerate an object array left
        # behind by an older run so the loader never hands matplotlib an object
        # dtype (imshow refuses it)
        if raw.dtype == object:
            maps = [np.asarray(m, dtype=np.uint8) for m in raw]
        else:
            maps = [np.asarray(m, dtype=np.uint8) for m in raw]
        return WaferDataset(maps, [str(l) for l in d["labels"]],
                            source="synthetic surrogate (cached)")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    maps, labels = generate(n_synthetic)
    maps = [np.asarray(m, dtype=np.uint8) for m in maps]
    if len({m.shape for m in maps}) == 1:                 # uniform grid -> stack
        np.savez_compressed(cache, maps=np.stack(maps), labels=np.array(labels))
    else:
        np.savez_compressed(cache, maps=np.array(maps, dtype=object),
                            labels=np.array(labels))
    return WaferDataset(maps, labels, source="synthetic surrogate")
