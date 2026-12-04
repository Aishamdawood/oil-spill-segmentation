"""Segmentation metrics from a confusion matrix."""

from __future__ import annotations

import numpy as np

from . import CLASSES


def confusion_matrix(pred: np.ndarray, target: np.ndarray, n_classes: int = 5) -> np.ndarray:
    """Rows are the true class, columns the predicted class."""
    idx = target.astype(np.int64).ravel() * n_classes + pred.astype(np.int64).ravel()
    return np.bincount(idx, minlength=n_classes**2).reshape(n_classes, n_classes)


def iou_per_class(cm: np.ndarray) -> np.ndarray:
    inter = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    return np.divide(inter, union, out=np.full(len(cm), np.nan), where=union > 0)


def prf(tp: float, fp: float, fn: float) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def summarize(cm: np.ndarray, oil: int = 1) -> dict:
    iou = iou_per_class(cm)
    tp = cm[oil, oil]
    out = {
        "iou": {
            c: (None if np.isnan(v) else round(float(v), 4))
            for c, v in zip(CLASSES, iou, strict=True)
        },
        "mean_iou": round(float(np.nanmean(iou)), 4),
        "pixel_accuracy": round(float(np.diag(cm).sum() / cm.sum()), 4),
        "oil": {
            k: round(v, 4) for k, v in prf(tp, cm[:, oil].sum() - tp, cm[oil].sum() - tp).items()
        },
    }
    return out
