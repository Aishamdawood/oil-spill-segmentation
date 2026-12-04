"""Training loop with validation, best-model checkpointing, and resume."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SceneDataset
from .losses import CombinedLoss, class_weights
from .metrics import confusion_matrix, iou_per_class
from .model import UNet, count_parameters
from .synth import generate_dataset


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 16
    lr: float = 2e-3
    crop: int = 96
    size: int = 128
    n_train: int = 640
    n_val: int = 96
    seed: int = 0
    base: int = 16
    depth: int = 3
    dice_weight: float = 0.5
    out: str = "artifacts"


@torch.no_grad()
def predict_probs(model: torch.nn.Module, images: np.ndarray, batch: int = 32) -> np.ndarray:
    from .data import normalize

    model.eval()
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(normalize(images[i : i + batch]))[:, None]
        out.append(model(x).softmax(1).numpy())
    return np.concatenate(out)


def validate(model: torch.nn.Module, images: np.ndarray, masks: np.ndarray) -> tuple[float, float]:
    cm = confusion_matrix(predict_probs(model, images).argmax(1), masks)
    iou = iou_per_class(cm)
    return float(np.nanmean(iou)), float(iou[1])


def train(cfg: TrainConfig, resume: bool = False, max_seconds: float | None = None) -> list[dict]:
    torch.manual_seed(cfg.seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    Xtr, Ytr = generate_dataset(cfg.n_train, seed=cfg.seed + 1, size=cfg.size)
    Xva, Yva = generate_dataset(cfg.n_val, seed=cfg.seed + 2, size=cfg.size)
    loader = DataLoader(
        SceneDataset(Xtr, Ytr, crop=cfg.crop, augment=True, seed=cfg.seed),
        batch_size=cfg.batch_size,
        shuffle=True,
    )

    model = UNet(1, 5, cfg.base, cfg.depth)
    loss_fn = CombinedLoss(class_weights(Ytr), cfg.dice_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    history, start, best = [], 0, -1.0

    last = out / "last.pt"
    if resume and last.exists():
        ckpt = torch.load(last, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        history, start, best = ckpt["history"], ckpt["epoch"], ckpt["best"]
        print(f"Resumed from epoch {start}")

    print(
        f"U-Net with {count_parameters(model):,} parameters; {len(Xtr)} train / {len(Xva)} val scenes"
    )
    t0 = time.time()
    for epoch in range(start, cfg.epochs):
        model.train()
        losses = []
        for x, y in loader:
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        miou, oil_iou = validate(model, Xva, Yva)
        history.append({"epoch": epoch + 1, "train_loss": round(float(np.mean(losses)), 4),
                        "val_miou": round(miou, 4), "val_oil_iou": round(oil_iou, 4)})  # fmt: skip
        print(history[-1], flush=True)
        if miou > best:
            best = miou
            torch.save(
                {"model": model.state_dict(), "config": asdict(cfg), "val_miou": miou},
                out / "model.pt",
            )
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "history": history, "epoch": epoch + 1, "best": best}, last)  # fmt: skip
        (out / "history.json").write_text(json.dumps(history, indent=1))
        if max_seconds and time.time() - t0 > max_seconds and epoch + 1 < cfg.epochs:
            print(f"Time budget reached after epoch {epoch + 1}; rerun with --resume to continue")
            break
    return history
