# Architecture and method

```mermaid
flowchart LR
  A[SAR scene] --> B[Normalise + augment]
  B --> C[U-Net]
  C --> D[Per-pixel classes]
  D --> E[Oil alert]
  L[Weighted CE + Dice] -.-> C
  D --> M[Metrics]
```

## Components

1. **Synthetic generator** (`synth.py`): sea backscatter is a wind-modulated mean times 4-look gamma
   speckle. Look-alikes are broad, soft dark patches (moderate damping). Oil is a meandering,
   sharp-edged, strongly damped stroke, sometimes with a smear near its source. Ships are small bright
   boxes, and land is a brighter, rougher region. Masks carry five classes.
2. **Dataset** (`data.py`): in-memory scenes with random crop (96 of 128 pixels), 90-degree rotations
   and flips. A test proves image and mask stay aligned through augmentation. A folder loader decodes
   RGB masks by nearest palette colour.
3. **Model** (`model.py`): U-Net with depth 3 and base width 16.
4. **Loss** (`losses.py`): `0.5 * weighted cross-entropy + 0.5 * soft Dice`, with weights proportional
   to the inverse square root of class frequency.
5. **Training** (`train.py`): AdamW (lr 2e-3, cosine schedule), batch 16, 15 epochs on 640 scenes.
   Validation mean IoU picks the best checkpoint. A full-state checkpoint allows resuming.
6. **Evaluation** (`evaluate.py`): confusion matrix, per-class IoU, oil precision/recall/F1, a
   threshold sweep on the oil probability, and a scene-level alert metric.
7. **Inference** (`predict.py`): reflect-pads any image to a multiple of 8, predicts, and crops back.

## Design decisions

- **Five classes, not two.** Naming the look-alike class forces the model to separate it from oil.
- **Dice plus weighted cross-entropy.** Either alone struggles with a 1% class.
- **Held-out seeds.** Training, validation, and test scenes use different generator seeds.
- **Honest scope.** The README and demo say the data is synthetic, and the loader exists so the same
  code can be evaluated on real labels.

## Known limitations

See the README. The largest is that no real SAR data was used.
