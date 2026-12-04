import pytest
import torch

from oilseg.losses import CombinedLoss, class_weights
from oilseg.model import UNet, count_parameters


def test_unet_shapes_gradients_and_size_check():
    model = UNet(base=8, depth=3)
    x = torch.randn(2, 1, 64, 64)
    y = model(x)
    assert y.shape == (2, 5, 64, 64)
    y.mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert count_parameters(model) > 0
    with pytest.raises(ValueError, match="divisible"):
        model(torch.randn(1, 1, 60, 60))
    assert UNet(base=4, depth=2)(torch.randn(1, 1, 16, 16)).shape == (1, 5, 16, 16)


def test_class_weights_favour_rare_classes():
    import numpy as np

    masks = np.zeros((4, 16, 16), dtype=np.int64)
    masks[:, :2, :2] = 1  # oil is rare
    w = class_weights(masks)
    assert w[1] > w[0] and float(w.mean()) == pytest.approx(1.0, abs=1e-5)


def test_loss_ranks_good_predictions_better():
    target = torch.randint(0, 5, (2, 8, 8))
    good = torch.nn.functional.one_hot(target, 5).permute(0, 3, 1, 2).float() * 10
    bad = torch.roll(good, 1, dims=1)
    loss = CombinedLoss()
    assert loss(good, target) < 0.05 < loss(bad, target)


def test_dice_weight_zero_equals_cross_entropy():
    logits, target = torch.randn(2, 5, 8, 8), torch.randint(0, 5, (2, 8, 8))
    expected = torch.nn.functional.cross_entropy(logits, target)
    assert torch.isclose(CombinedLoss(dice_weight=0.0)(logits, target), expected)
