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


def train_cnn(x_train, y_train, x_val, y_val, *, epochs: int = 12,
              batch_size: int = 64, lr: float = 2e-3, seed: int = 0,
              class_weight: np.ndarray | None = None,
              focal: bool = False, device: str = "cpu") -> Tuple[WaferCNN, TrainHistory]:
    """Train the CNN and return the model plus per-epoch history."""
    torch.manual_seed(seed)
    model = WaferCNN().to(device)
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
            opt.zero_grad()
            out = model(xt[idx])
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
    return model, hist


def predict_cnn(model: WaferCNN, maps: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(maps), batch):
            logits = model(to_tensor(maps[i:i + batch]))
            out.append(logits.argmax(1).numpy())
    return np.concatenate(out)
