"""Held-out evaluation: pixel metrics, oil threshold sweep, and scene-level detection."""

from __future__ import annotations

import numpy as np
import torch

from .metrics import confusion_matrix, prf, summarize
from .model import UNet
from .synth import generate_dataset
from .train import predict_probs

TEST_SEED = 999


def load_model(path: str) -> tuple[UNet, dict]:
    ckpt = torch.load(path, weights_only=False)
    cfg = ckpt["config"]
    model = UNet(1, 5, cfg["base"], cfg["depth"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def evaluate(
    model: torch.nn.Module, images: np.ndarray, masks: np.ndarray, min_oil_pixels: int = 30
) -> dict:
    probs = predict_probs(model, images)
    pred = probs.argmax(1)
    cm = confusion_matrix(pred, masks)
    result = summarize(cm)

    oil_true, oil_prob = masks == 1, probs[:, 1]
    sweep = []
    for t in np.linspace(0.1, 0.9, 9):
        p = oil_prob >= t
        tp, fp, fn = (p & oil_true).sum(), (p & ~oil_true).sum(), (~p & oil_true).sum()
        sweep.append(
            {
                "threshold": round(float(t), 2),
                **{k: round(v, 4) for k, v in prf(tp, fp, fn).items()},
            }
        )
    result["oil_threshold_sweep"] = sweep

    scene_true = oil_true.reshape(len(masks), -1).sum(1) >= 1
    scene_pred = (pred == 1).reshape(len(masks), -1).sum(1) >= min_oil_pixels
    tp, fp, fn = (
        (scene_pred & scene_true).sum(),
        (scene_pred & ~scene_true).sum(),
        (~scene_pred & scene_true).sum(),
    )
    result["scene_level_oil_detection"] = {
        "min_oil_pixels": min_oil_pixels, "scenes": len(masks), "scenes_with_oil": int(scene_true.sum()),
        **{k: round(v, 4) for k, v in prf(tp, fp, fn).items()},
    }  # fmt: skip

    oil_row = cm[1] / max(cm[1].sum(), 1)
    result["oil_pixels_labelled_as"] = {c: round(float(v), 4) for c, v in zip(
        ("sea", "oil", "look_alike", "ship", "land"), oil_row, strict=True)}  # fmt: skip
    result["confusion_matrix"] = cm.tolist()
    return result


def test_set(n: int = 150, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    return generate_dataset(n, seed=TEST_SEED, size=size)
