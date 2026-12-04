"""Loss for severe class imbalance: class-weighted cross-entropy plus soft Dice."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def class_weights(masks: np.ndarray, n_classes: int = 5) -> torch.Tensor:
    """Inverse-square-root frequency weights, normalised to mean 1 (gentler than inverse frequency)."""
    freq = np.bincount(masks.ravel(), minlength=n_classes).astype(np.float64)
    freq = np.maximum(freq / freq.sum(), 1e-6)
    w = 1 / np.sqrt(freq)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


class CombinedLoss(nn.Module):
    """``(1 - a) * weighted cross-entropy + a * soft Dice``.

    Cross-entropy gives stable per-pixel gradients; Dice directly rewards overlap, so a tiny oil
    class cannot be ignored just because the sea is 80% of the pixels.
    """

    def __init__(self, weights: torch.Tensor | None = None, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.register_buffer("weights", weights if weights is not None else None)
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=self.weights)
        probs = logits.softmax(1)
        onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
        inter = (probs * onehot).sum((0, 2, 3))
        denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
        dice = 1 - (2 * inter + 1.0) / (denom + 1.0)
        return (1 - self.dice_weight) * ce + self.dice_weight * dice.mean()
