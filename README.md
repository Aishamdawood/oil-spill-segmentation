# Oil Spill Detection from Satellite Imagery

![CI](https://github.com/Aishamdawood/oil-spill-segmentation/actions/workflows/ci.yml/badge.svg)
**[Live demo](https://aishamdawood.github.io/oil-spill-segmentation/)** · Python 3.10+ · PyTorch · MIT

A **U-Net semantic segmentation** model that labels every pixel of a satellite radar (SAR) image as
**sea, oil, look-alike, ship, or land**, built to handle the two hard problems of oil spill
detection: oil is only about 1% of the pixels, and dark **look-alikes** (low-wind areas, rain cells)
fool simple detectors.

> **Read this first: the data is synthetic.** Real labelled SAR imagery cannot be downloaded in the
> environment this was built in, so the repo ships a **synthetic SAR scene generator** that mimics the
> physics (speckle, wind-driven sea texture, damped slicks, soft look-alikes, bright ships and land).
> Every number below comes from **held-out synthetic scenes** and says nothing about performance on
> real Sentinel-1 data. The code includes a loader for real labelled data so the same pipeline can be
> pointed at it (see [Using real data](#using-real-data)).

## Results (150 held-out synthetic scenes)

| Class | IoU |
|---|---:|
| Sea | 92.7% |
| **Oil** | **67.8%** |
| Look-alike | 36.9% |
| Ship | 98.5% |
| Land | 94.4% |
| **Mean IoU** | **78.0%** |

- **Oil (pixel level):** precision 80.6%, recall 81.1%, F1 80.8%.
- **Scene-level alert** (flag a scene with 30+ predicted oil pixels): precision 98.0%, recall 97.0%,
  F1 97.5% across 100 scenes with oil and 50 without.
- **Oil vs look-alike:** only 2.8% of true oil pixels were labelled look-alike. Look-alike IoU is the
  weakest class (36.9%) because faint low-wind areas are genuinely ambiguous.
- **Threshold trade-off:** on the oil probability, precision rises from 65% to 93% as recall falls from
  89% to 65% between thresholds 0.1 and 0.9 (`artifacts/metrics.json`). The live demo lets you drag the
  threshold and watch it on individual scenes.

## Architecture

```mermaid
flowchart LR
  A[SAR scene<br/>grayscale] --> B[Normalise + augment<br/>crop, flip, rotate]
  B --> C[U-Net<br/>0.48M parameters]
  C --> D[Per-pixel classes<br/>sea, oil, look-alike, ship, land]
  D --> E[Oil alert<br/>threshold, scene flag]
  L[Loss<br/>weighted CE + Dice] -.-> C
  D --> M[Metrics<br/>IoU, precision, recall]
```

**The U-Net** (`src/oilseg/model.py`): a 3-level encoder (16, 32, 64 channels) with a 128-channel
bottleneck, a mirrored decoder with transposed convolutions, and skip connections that carry fine
spatial detail (thin slick edges) across the bottleneck. Each block is two 3x3 convolutions with
batch norm and ReLU. 482,517 parameters, small enough to train on a laptop CPU.

## Technology

| Technology | Used for |
|---|---|
| **PyTorch** | The U-Net, the training loop, checkpointing, and CPU inference |
| **Semantic segmentation (U-Net)** | Per-pixel classification, so you get the slick's shape and area, not just a scene flag |
| **Weighted cross-entropy + soft Dice loss** | Counters class imbalance: inverse-square-root frequency weights keep rare classes in play, and Dice rewards overlap directly |
| **NumPy + SciPy** | The synthetic SAR generator: multiplicative speckle (gamma-distributed, 4 looks), smoothed noise for wind texture, random-walk slick geometry |
| **Pillow** | Image and mask I/O, overlays, and the palette decoder for real labelled data |
| **pytest + ruff** | 18 tests: generator physics, model shapes and gradients, loss behaviour, metrics, augmentation alignment, training, resume, evaluation, CLI |
| **GitHub Actions** | Lint and tests on Python 3.10 to 3.12, with the CPU build of PyTorch |
| **Vanilla JS + Canvas** | The live demo: model predictions on held-out scenes with an interactive threshold |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build; or use your CUDA build
pip install -e ".[dev]"

oilseg train --epochs 15            # about 6 minutes on a single CPU thread
oilseg evaluate                     # writes artifacts/metrics.json
oilseg predict --image my_scene.png --out overlay.png
```

Trained weights (`artifacts/model.pt`, 2 MB), training history, and metrics are committed, so
`evaluate` and `predict` work immediately.

## Why it is hard, and how this handles it

| Challenge | What the repo does |
|---|---|
| Oil is about 1% of pixels | Class-weighted cross-entropy plus Dice loss; the synthetic data has the same imbalance (oil 1.2%, look-alike 6%, ships 0.09%) |
| Look-alikes look like oil | A separate look-alike class, so the model learns the difference (slicks are thin and sharp-edged; low-wind areas are broad and soft) |
| Multiplicative speckle noise | Training and test scenes use gamma speckle; random crops and rotations stop the model memorising layouts |
| Scene-level decisions matter more than pixels | A scene-level alert metric alongside pixel IoU |
| Threshold choice is an operating decision | Oil probability is exposed and swept, not hidden behind an argmax |

## Using real data

Public Sentinel-1 oil spill resources found while researching this project:

- **Krestenitis et al. (2019), Remote Sensing:** about 1,000 Sentinel-1 SAR images with masks for five
  classes (oil spill, look-alike, ship, land, sea), with oil spill reports from EMSA CleanSeaNet. Oil
  is about 1% of training pixels. A 2025 ESSD paper describes it as not openly available, so check how to obtain it
  and its terms before use.
- **Yang et al. (2025), Earth System Science Data:** labelled oil slicks and look-alikes from
  Sentinel-1 in the Eastern Mediterranean, with 2,850 image patches (DOI 10.1594/PANGAEA.980773).
  Its labels are object-level (it is used to evaluate oil slick object detectors), so you would need segmentation masks of your own.

To train on labelled data in the first dataset's colour scheme (sea black, oil cyan, look-alike red,
ship brown, land green), put images in `data/images/` and masks in `data/masks/` with matching file
names, then load them with `oilseg.data.load_folder` and pass the arrays to `SceneDataset`. The
`evaluate` command also accepts `--data <folder>` to score a trained model on real labelled scenes.

## Project layout

```text
src/oilseg/   synth.py (SAR generator), model.py (U-Net), losses.py, metrics.py, data.py,
              train.py, evaluate.py, predict.py, cli.py
tests/        generator, model and loss, metrics and data, training and prediction
artifacts/    model.pt, history.json, metrics.json
scripts/      build_demo.py (exports predictions for the live demo)
docs/         index.html (front page and demo), demo_data.js, architecture.md
```

## Live demo (GitHub Pages)

In the repository settings choose **Pages**, then **Deploy from a branch**, branch `main`, folder
`/docs`. The page appears at `https://aishamdawood.github.io/oil-spill-segmentation/`. To refresh the
demo after retraining, run `python scripts/build_demo.py`.

## Limitations and roadmap

- **Synthetic data only.** Real SAR has incidence-angle effects, varied sea states, and many more
  look-alike types. Expect lower scores on real data, and always validate on it.
- Single-channel input at 128x128. Real scenes are far larger and would be tiled with overlap.
- Planned: train and evaluate on a real labelled dataset, add Sentinel-1 VV/VH dual-polarisation
  input, wind-speed context as an extra channel, and a stronger encoder (for example a pretrained
  ResNet backbone).

## License

MIT
