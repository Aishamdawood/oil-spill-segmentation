"""Command line: train, evaluate, predict."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .data import load_folder
from .evaluate import evaluate, load_model, test_set
from .predict import load_gray, overlay, predict_image
from .train import TrainConfig, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="oilseg", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="Train a U-Net on synthetic SAR scenes")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--n-train", type=int, default=640)
    t.add_argument("--out", default="artifacts")
    t.add_argument(
        "--max-seconds", type=float, default=None, help="Stop after this budget; use --resume"
    )
    t.add_argument("--resume", action="store_true")
    e = sub.add_parser(
        "evaluate", help="Evaluate on the held-out synthetic test set or a real folder"
    )
    e.add_argument("--model", default="artifacts/model.pt")
    e.add_argument("--data", default=None, help="Folder with images/ and masks/ (optional)")
    e.add_argument("--out", default="artifacts/metrics.json")
    p = sub.add_parser("predict", help="Segment one grayscale SAR image")
    p.add_argument("--model", default="artifacts/model.pt")
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="prediction.png")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        cfg = TrainConfig(epochs=args.epochs, n_train=args.n_train, out=args.out)
        train(cfg, resume=args.resume, max_seconds=args.max_seconds)
    elif args.command == "evaluate":
        model, cfg = load_model(args.model)
        X, Y = load_folder(args.data, cfg["size"]) if args.data else test_set(size=cfg["size"])
        result = evaluate(model, X, Y)
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(
            json.dumps(
                {k: result[k] for k in ("iou", "mean_iou", "oil", "scene_level_oil_detection")},
                indent=1,
            )
        )
    else:
        model, cfg = load_model(args.model)
        img = load_gray(args.image)
        classes, _ = predict_image(model, img, cfg["depth"])
        Image.fromarray(overlay(img, classes)).save(args.out)
        print(f"Wrote overlay to {args.out}; oil pixels: {int((classes == 1).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
