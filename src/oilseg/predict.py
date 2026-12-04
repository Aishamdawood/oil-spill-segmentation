"""Inference on a single image, plus colour overlays."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .data import PALETTE, normalize


@torch.no_grad()
def predict_image(
    model: torch.nn.Module, img: np.ndarray, depth: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(class_map, oil_probability)`` for a grayscale uint8 image of any size."""
    model.eval()
    h, w = img.shape
    factor = 2**depth
    ph, pw = (-h) % factor, (-w) % factor
    x = torch.from_numpy(np.pad(normalize(img), ((0, ph), (0, pw)), mode="reflect"))[None, None]
    probs = model(x).softmax(1)[0].numpy()[:, :h, :w]
    return probs.argmax(0).astype(np.uint8), probs[1]


def overlay(img: np.ndarray, classes: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend the class colours over the grayscale image (sea stays untinted)."""
    base = np.stack([img] * 3, -1).astype(float)
    tint = PALETTE[classes].astype(float)
    weight = (classes > 0)[..., None] * alpha
    return (base * (1 - weight) + tint * weight).astype(np.uint8)


def load_gray(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
