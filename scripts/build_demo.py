"""Export model predictions on held-out synthetic scenes for the browser demo (docs/demo_data.js).

Usage: python scripts/build_demo.py
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from oilseg.data import PALETTE
from oilseg.evaluate import load_model, test_set
from oilseg.train import predict_probs

ROOT = Path(__file__).resolve().parents[1]


def png_b64(arr: np.ndarray, mode: str) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def class_overlay(classes: np.ndarray) -> np.ndarray:
    rgba = np.zeros((*classes.shape, 4), dtype=np.uint8)
    rgba[..., :3] = PALETTE[classes]
    rgba[..., 3] = np.where(classes > 0, 170, 0)
    return rgba


def pick_scenes(masks: np.ndarray, pred: np.ndarray) -> list[tuple[int, str, str]]:
    oil_t, oil_p = masks == 1, pred == 1
    n = len(masks)
    inter = (oil_t & oil_p).reshape(n, -1).sum(1)
    union = (oil_t | oil_p).reshape(n, -1).sum(1)
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    oil_px = oil_t.reshape(n, -1).sum(1)
    has = lambda c: (masks == c).reshape(n, -1).any(1)  # noqa: E731
    chosen: list[tuple[int, str, str]] = []

    def add(i: int, title: str, note: str) -> None:
        if all(i != c[0] for c in chosen):
            chosen.append((int(i), title, note))

    good = [i for i in range(n) if oil_px[i] > 150 and has(2)[i] and iou[i] > 0.75]
    add(good[0], "Oil with look-alikes", "A confident detection: thin dark slicks, with softer low-wind look-alikes nearby.")
    add(good[1], "Multiple slicks", "Several slicks in one scene.")
    land = [i for i in range(n) if oil_px[i] > 100 and has(4)[i] and not np.isnan(iou[i])]
    add(land[0], "Oil near land", "Bright, rough land next to dark slicks.")
    hard = [i for i in range(n) if oil_px[i] > 150 and not np.isnan(iou[i])]
    add(min(hard, key=lambda i: iou[i]), "Hard case", "One of the weakest oil results in the test set.")
    clean = [i for i in range(n) if oil_px[i] == 0 and has(2)[i]]
    add(clean[0], "False-alarm test", "Look-alikes but no oil. Any cyan here is a false alarm.")
    ships = [i for i in range(n) if oil_px[i] > 100 and has(3)[i] and not np.isnan(iou[i])]
    add(ships[-1], "Ships and oil", "Bright ships must not be confused with slicks.")
    return chosen


def main() -> None:
    model, _ = load_model(str(ROOT / "artifacts" / "model.pt"))
    X, Y = test_set()
    probs = predict_probs(model, X)
    pred = probs.argmax(1)
    scenes = []
    for i, title, note in pick_scenes(Y, pred):
        q = np.rint(probs[i, 1] * 15).astype(np.uint8).ravel()
        if len(q) % 2:
            q = np.append(q, 0)
        packed = (q[0::2] << 4) | q[1::2]
        scenes.append({
            "title": title, "note": note,
            "sar": png_b64(X[i], "L"),
            "gt": png_b64(class_overlay(Y[i]), "RGBA"),
            "pred": png_b64(class_overlay(pred[i]), "RGBA"),
            "prob": base64.b64encode(packed.tobytes()).decode(),
            "bits": base64.b64encode(np.packbits((Y[i] == 1).ravel()).tobytes()).decode(),
        })  # fmt: skip
    metrics = json.loads((ROOT / "artifacts" / "metrics.json").read_text())
    data = {
        "size": int(X.shape[1]),
        "scenes": scenes,
        "history": json.loads((ROOT / "artifacts" / "history.json").read_text()),
        "metrics": {k: metrics[k] for k in ("iou", "mean_iou", "oil", "scene_level_oil_detection", "oil_threshold_sweep")},
    }
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "demo_data.js").write_text("window.DEMO=" + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"Wrote docs/demo_data.js with {len(scenes)} scenes")


if __name__ == "__main__":
    main()
