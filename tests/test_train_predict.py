import json

import numpy as np
from PIL import Image

from oilseg.cli import main
from oilseg.evaluate import evaluate, load_model
from oilseg.predict import overlay, predict_image
from oilseg.synth import generate_dataset
from oilseg.train import TrainConfig, train


def cfg(out, epochs):
    return TrainConfig(epochs=epochs, batch_size=8, crop=32, size=32, n_train=48, n_val=16,
                       base=8, depth=2, out=str(out))  # fmt: skip


def test_training_reduces_loss_and_saves_artifacts(tmp_path):
    history = train(cfg(tmp_path, 4))
    assert len(history) == 4
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert (tmp_path / "model.pt").exists() and json.loads((tmp_path / "history.json").read_text())


def test_resume_continues_from_checkpoint(tmp_path):
    train(cfg(tmp_path, 2))
    history = train(cfg(tmp_path, 3), resume=True)
    assert [h["epoch"] for h in history] == [1, 2, 3]


def test_evaluate_returns_expected_sections(tiny_model_path):
    model, _ = load_model(tiny_model_path)
    X, Y = generate_dataset(12, seed=5, size=32)
    result = evaluate(model, X, Y, min_oil_pixels=5)
    assert {"iou", "mean_iou", "oil", "oil_threshold_sweep", "scene_level_oil_detection",
            "oil_pixels_labelled_as", "confusion_matrix"} <= set(result)  # fmt: skip
    assert len(result["oil_threshold_sweep"]) == 9
    assert np.array(result["confusion_matrix"]).sum() == 12 * 32 * 32


def test_predict_handles_odd_sizes_and_overlay(tiny_model_path):
    model, cfg_ = load_model(tiny_model_path)
    img = np.random.default_rng(0).integers(0, 255, (45, 37), dtype=np.uint8)
    classes, prob = predict_image(model, img, cfg_["depth"])
    assert classes.shape == prob.shape == (45, 37) and 0 <= prob.min() and prob.max() <= 1
    out = overlay(img, np.zeros_like(classes))
    assert out.shape == (45, 37, 3) and np.array_equal(out[..., 0], img)  # sea is untinted


def test_cli_predict_end_to_end(tiny_model_path, tmp_path, capsys):
    path = tmp_path / "scene.png"
    Image.fromarray(np.random.default_rng(1).integers(0, 255, (40, 40), dtype=np.uint8)).save(path)
    out = tmp_path / "out.png"
    assert (
        main(["predict", "--model", tiny_model_path, "--image", str(path), "--out", str(out)]) == 0
    )
    assert out.exists() and "oil pixels" in capsys.readouterr().out
