import numpy as np

from oilseg.synth import generate_dataset, generate_scene


def test_shapes_and_determinism():
    img, mask = generate_scene(np.random.default_rng(0), 64)
    assert img.shape == mask.shape == (64, 64) and img.dtype == mask.dtype == np.uint8
    again = generate_scene(np.random.default_rng(0), 64)
    assert np.array_equal(img, again[0]) and np.array_equal(mask, again[1])


def test_all_five_classes_appear():
    _, masks = generate_dataset(80, seed=1, size=64)
    assert set(np.unique(masks)) == {0, 1, 2, 3, 4}


def test_class_imbalance_is_realistic():
    _, masks = generate_dataset(80, seed=2, size=64)
    assert (masks == 0).mean() > 0.6  # mostly sea
    assert 0 < (masks == 1).mean() < 0.05  # oil is rare


def test_physics_oil_is_dark_ships_and_land_are_bright():
    imgs, masks = generate_dataset(80, seed=3, size=64)
    mean = lambda c: imgs[masks == c].mean()  # noqa: E731
    assert mean(1) < mean(0) < mean(4)
    assert mean(3) > mean(0)
    assert mean(2) < mean(0)
