"""Datasets: synthetic scenes, and a folder loader for real labelled SAR data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# Class colours used by the public Sentinel-1 oil spill benchmark (Krestenitis et al., 2019):
# sea black, oil spill cyan, look-alike red, ship brown, land green.
PALETTE = np.array(
    [[0, 0, 0], [0, 255, 255], [255, 0, 0], [153, 76, 0], [0, 153, 0]], dtype=np.uint8
)
MEAN, STD = 0.45, 0.25


def normalize(img: np.ndarray) -> np.ndarray:
    """uint8 image (H, W) -> float32 (H, W), roughly zero mean and unit variance."""
    return ((img.astype(np.float32) / 255.0) - MEAN) / STD


class SceneDataset(Dataset):
    """In-memory images and masks with optional random crop and flip/rotate augmentation."""

    def __init__(self, images: np.ndarray, masks: np.ndarray, crop: int | None = None,
                 augment: bool = False, seed: int = 0) -> None:  # fmt: skip
        if len(images) != len(masks):
            raise ValueError("images and masks must have the same length")
        self.images, self.masks, self.crop, self.augment = images, masks, crop, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        img, mask = self.images[i], self.masks[i]
        if self.crop:
            h, w = img.shape
            y, x = self.rng.integers(0, h - self.crop + 1), self.rng.integers(0, w - self.crop + 1)
            img, mask = (
                img[y : y + self.crop, x : x + self.crop],
                mask[y : y + self.crop, x : x + self.crop],
            )
        if self.augment:
            k = int(self.rng.integers(0, 4))
            img, mask = np.rot90(img, k), np.rot90(mask, k)
            if self.rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(normalize(img)))[None]
        y = torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64))
        return x, y


def rgb_mask_to_classes(rgb: np.ndarray) -> np.ndarray:
    """Map an RGB label image to class ids by nearest palette colour (robust to JPEG noise)."""
    dist = ((rgb[..., None, :].astype(int) - PALETTE[None, None]) ** 2).sum(-1)
    return dist.argmin(-1).astype(np.uint8)


def load_folder(root: str | Path, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Load ``root/images/*`` and ``root/masks/*`` (matching file stems) at ``size`` x ``size``."""
    root = Path(root)
    images, masks = [], []
    for path in sorted((root / "images").glob("*")):
        candidates = list((root / "masks").glob(f"{path.stem}.*"))
        if not candidates:
            raise FileNotFoundError(f"No mask found for {path.name}")
        img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
        msk = Image.open(candidates[0]).convert("RGB").resize((size, size), Image.NEAREST)
        images.append(np.asarray(img, dtype=np.uint8))
        masks.append(rgb_mask_to_classes(np.asarray(msk)))
    if not images:
        raise FileNotFoundError(f"No images found in {root / 'images'}")
    return np.stack(images), np.stack(masks)
