import numpy as np
import pytest
from PIL import Image

from oilseg.data import MEAN, PALETTE, STD, SceneDataset, load_folder, rgb_mask_to_classes
from oilseg.metrics import confusion_matrix, iou_per_class, summarize


def test_confusion_and_iou():
    target = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    cm = confusion_matrix(pred, target, 2)
    assert cm.tolist() == [[1, 1], [0, 2]]
    assert iou_per_class(cm).tolist() == pytest.approx([0.5, 2 / 3])


def test_summary_handles_absent_classes():
    target = np.array([[0, 1], [1, 1]])
    s = summarize(confusion_matrix(target, target))
    assert s["oil"]["f1"] == 1.0 and s["iou"]["ship"] is None and s["mean_iou"] == 1.0


def test_palette_decoding_is_robust_to_noise():
    rgb = PALETTE[np.arange(5)][None]
    noisy = np.clip(rgb.astype(int) + np.random.default_rng(0).integers(-12, 13, rgb.shape), 0, 255)
    assert rgb_mask_to_classes(noisy).tolist() == [[0, 1, 2, 3, 4]]


def test_augmentation_keeps_image_and_mask_aligned():
    masks = np.random.default_rng(0).integers(0, 5, (6, 40, 40), dtype=np.uint8)
    images = masks * 50  # intensity encodes the class
    ds = SceneDataset(images, masks, crop=32, augment=True, seed=1)
    for i in range(len(ds)):
        x, y = ds[i]
        assert x.shape == (1, 32, 32) and y.shape == (32, 32)
        recovered = np.rint((x[0].numpy() * STD + MEAN) * 255 / 50)
        assert np.array_equal(recovered, y.numpy())


def test_load_folder(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(np.full((20, 20), 100, np.uint8)).save(tmp_path / "images" / "a.png")
    Image.fromarray(np.tile(PALETTE[1], (20, 20, 1))).save(tmp_path / "masks" / "a.png")
    X, Y = load_folder(tmp_path, size=16)
    assert X.shape == Y.shape == (1, 16, 16) and (Y == 1).all()
    Image.fromarray(np.zeros((20, 20), np.uint8)).save(tmp_path / "images" / "b.png")
    with pytest.raises(FileNotFoundError, match="b.png"):
        load_folder(tmp_path, size=16)
