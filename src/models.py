"""Models for the wafer-map study: classical baselines and a compact 2-D CNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Classical baselines
# ---------------------------------------------------------------------------
def majority_baseline(y_train: np.ndarray, y_test: np.ndarray) -> Dict[str, np.ndarray]:
    """Always predict the most frequent training class."""
    values, counts = np.unique(y_train, return_counts=True)
    pred = np.full_like(y_test, values[np.argmax(counts)])
    return {"pred": pred}


# ---------------------------------------------------------------------------
# CNN
# ---------------------------------------------------------------------------
class WaferCNN(nn.Module):
    """Small VGG-style network; 40x40 input, ~120k parameters.

    ``in_channels=3`` because :func:`to_tensor` encodes the three wafer codes
    (0 = outside, 1 = good die, 2 = failing die) as a one-hot stack.  Feeding the
    raw integer map as a single channel instead would impose a false ordinal
    relationship between the codes.
    """

    def __init__(self, n_classes: int = 9, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017)."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        logpt = logp.gather(1, target[:, None]).squeeze(1)
        pt = logpt.exp()
        loss = -((1 - pt) ** self.gamma) * logpt
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


@dataclass
class TrainHistory:
    train_loss: list
    val_loss: list
    val_acc: list
    val_f1: list


def to_tensor(maps: np.ndarray) -> torch.Tensor:
    """Encode 0/1/2 wafer codes into a 3-channel one-hot tensor."""
    x = np.zeros((len(maps), 3, *maps.shape[1:]), dtype=np.float32)
    for k in range(3):
        x[:, k] = (maps == k).astype(np.float32)
    return torch.from_numpy(x)


def _d4_batch(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Apply an independent D4 symmetry element to every sample in the batch.

    The eight elements of D4 - four rotations times an optional mirror - are the
    exact symmetry group of the square die grid, and they are *label-preserving*
    for every class in the WM-811K taxonomy: ``Edge-Loc`` means "localised at
    the edge", not "at three o'clock", so rotating the map does not change its
    label.  Same for ``Loc``, ``Scratch`` and ``Random``.

    Deliberately excluded: translations, and rotations by arbitrary angles.
    A 5-pixel shift turns a ``Center`` map into a ``Loc`` map, and a 30-degree
    rotation destroys the axis-aligned ``Edge-Ring`` geometry, so augmentation
    outside D4 would teach the network a false invariance - it would have to
    *unlearn* the very feature the class is defined by.  Integer rotations and
    flips also need no interpolation, so the die codes stay exactly {0, 1, 2}.
    """
    n = x.shape[0]
    ks = torch.randint(0, 4, (n,), generator=gen)
    flips = torch.randint(0, 2, (n,), generator=gen)
    out = torch.empty_like(x)
    for k in range(4):
        sel = (ks == k).nonzero(as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        part = torch.rot90(x[sel], k, dims=(2, 3))
        mirrored = (flips[sel] == 1).nonzero(as_tuple=True)[0]
        if mirrored.numel():
            part[mirrored] = torch.flip(part[mirrored], dims=(3,))
        out[sel] = part
    return out


def train_cnn(x_train, y_train, x_val, y_val, *, epochs: int = 12,
              batch_size: int = 64, lr: float = 2e-3, seed: int = 0,
              class_weight: np.ndarray | None = None,
              focal: bool = False, augment: bool = False,
              n_classes: int = 9, on_epoch=None,
              device: str = "cpu") -> Tuple[WaferCNN, TrainHistory]:
    """Train the CNN and return the model plus per-epoch history.

    ``augment`` draws a fresh D4 element per sample per epoch (see
    :func:`_d4_batch`).  ``on_epoch`` is called as ``on_epoch(epoch, model)``
    after each epoch's validation pass, so a caller can snapshot state without
    forking this function.
    """
    torch.manual_seed(seed)
    aug_gen = torch.Generator().manual_seed(seed + 10_000)
    model = WaferCNN(n_classes=n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    weight = None
    if class_weight is not None:
        weight = torch.tensor(class_weight, dtype=torch.float32, device=device)
    loss_fn = FocalLoss(2.0, weight) if focal else nn.CrossEntropyLoss(weight=weight)

    xt = to_tensor(x_train).to(device)
    yt = torch.from_numpy(y_train).to(device)
    xv = to_tensor(x_val).to(device)
    yv = torch.from_numpy(y_val).to(device)

    hist = TrainHistory([], [], [], [])
    n = len(xt)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = _d4_batch(xt[idx], aug_gen) if augment else xt[idx]
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(xv)
            val_loss = nn.functional.cross_entropy(val_logits, yv).item()
            pred = val_logits.argmax(1).cpu().numpy()
        from sklearn.metrics import f1_score
        hist.train_loss.append(total / n)
        hist.val_loss.append(val_loss)
        hist.val_acc.append(float((pred == y_val).mean()))
        hist.val_f1.append(float(f1_score(y_val, pred, average="macro", zero_division=0)))
        if on_epoch is not None:
            on_epoch(epoch, model)
    return model, hist


def predict_cnn(model: WaferCNN, maps: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(maps), batch):
            logits = model(to_tensor(maps[i:i + batch]))
            out.append(logits.argmax(1).numpy())
    return np.concatenate(out)
