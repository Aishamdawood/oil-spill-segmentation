"""Synthetic SAR-style scenes with five-class masks.

ILLUSTRATIVE ONLY. These scenes mimic the *physics* that makes oil spill detection hard, not real
satellite data: multiplicative speckle, wind-driven sea texture, oil slicks that dampen backscatter
(dark, elongated, sharp-edged), look-alikes such as low-wind areas that also look dark (but are
broader and softer), bright ships, and bright textured land. Real results need real data
(see the README for public datasets).

Classes: 0 sea, 1 oil, 2 look-alike, 3 ship, 4 land (the same classes as the Krestenitis et al.
Sentinel-1 benchmark).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

SEA, OIL, LOOK_ALIKE, SHIP, LAND = range(5)


def _smooth_noise(rng: np.random.Generator, size: int, sigma: float) -> np.ndarray:
    """Zero-mean, unit-variance low-frequency noise."""
    n = gaussian_filter(rng.standard_normal((size, size)), sigma, mode="wrap")
    return (n - n.mean()) / (n.std() + 1e-9)


def _curvy_stroke(rng: np.random.Generator, size: int, width: float) -> np.ndarray:
    """A meandering line (random-walk heading), as left by a moving vessel or a leak."""
    canvas = np.zeros((size, size))
    x, y = rng.uniform(0.1, 0.9, 2) * size
    heading = rng.uniform(0, 2 * np.pi)
    for _ in range(int(rng.integers(40, 110))):
        heading += rng.normal(0, 0.18)
        x, y = x + np.cos(heading) * 1.6, y + np.sin(heading) * 1.6
        if not (0 <= x < size and 0 <= y < size):
            break
        canvas[int(y), int(x)] = 1.0
    return gaussian_filter(canvas, width) > (0.5 / (width * 2.5))


def _blob(rng: np.random.Generator, size: int, coverage: float, sigma: float) -> np.ndarray:
    """A smooth irregular patch covering roughly ``coverage`` of the image."""
    n = _smooth_noise(rng, size, sigma)
    return n > np.quantile(n, 1 - coverage)


def generate_scene(rng: np.random.Generator, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(image uint8 HxW, mask uint8 HxW)``."""
    mask = np.zeros((size, size), dtype=np.uint8)

    # Sea: wind-wave modulation times 4-look speckle.
    wind = rng.uniform(0.25, 0.55)
    sigma0 = wind * (1 + 0.18 * _smooth_noise(rng, size, 6))
    gain = np.ones((size, size))

    # Look-alikes (low-wind areas): broad, soft, moderately dark.
    for _ in range(int(rng.choice([0, 1, 2], p=[0.35, 0.4, 0.25]))):
        patch = _blob(rng, size, rng.uniform(0.04, 0.14), rng.uniform(5, 9))
        soft = gaussian_filter(patch.astype(float), 3.0)
        gain *= 1 - soft * rng.uniform(0.35, 0.6)
        mask[soft > 0.5] = LOOK_ALIKE

    # Oil: dark, sharp-edged, elongated, strongly damped.
    for _ in range(int(rng.choice([0, 1, 2, 3], p=[0.3, 0.4, 0.2, 0.1]))):
        stroke = _curvy_stroke(rng, size, rng.uniform(1.2, 2.6))
        if rng.random() < 0.5:  # many spills are a smear next to the source
            stroke |= _blob(rng, size, rng.uniform(0.01, 0.04), 3.5) & (
                gaussian_filter(stroke.astype(float), 6) > 0.02
            )
        soft = gaussian_filter(stroke.astype(float), 0.7)
        gain *= 1 - soft * rng.uniform(0.6, 0.85)
        mask[soft > 0.5] = OIL

    img = sigma0 * gain * rng.gamma(4.0, 1 / 4.0, (size, size))

    # Land: brighter, rougher, along one side of the scene.
    if rng.random() < 0.35:
        yy, xx = np.mgrid[0:size, 0:size] / size
        angle = rng.uniform(0, 2 * np.pi)
        edge = (xx - 0.5) * np.cos(angle) + (yy - 0.5) * np.sin(angle)
        edge = edge + 0.07 * _smooth_noise(rng, size, 5)
        land = edge > rng.uniform(0.15, 0.32)
        texture = (
            0.75 * (1 + 0.35 * _smooth_noise(rng, size, 2)) * rng.gamma(2.0, 1 / 2.0, (size, size))
        )
        img = np.where(land, texture, img)
        mask[land] = LAND

    # Ships: small, very bright, only over water.
    for _ in range(int(rng.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.2, 0.1]))):
        cy, cx = rng.integers(4, size - 4, 2)
        if mask[cy, cx] in (LAND, OIL):
            continue
        h, w = rng.integers(1, 3, 2)
        img[cy - h : cy + h + 1, cx - w : cx + w + 1] = rng.uniform(1.4, 2.2)
        mask[cy - h : cy + h + 1, cx - w : cx + w + 1] = SHIP

    img = np.clip(img, 0, 2.0) ** 0.6 / 2.0**0.6  # compress dynamic range like a dB display
    return (img * 255).astype(np.uint8), mask


def generate_dataset(n: int, seed: int, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pairs = [generate_scene(rng, size) for _ in range(n)]
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
