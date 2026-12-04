import pytest

from oilseg.train import TrainConfig, train


@pytest.fixture(scope="session")
def tiny_model_path(tmp_path_factory):
    """A tiny trained model shared by the evaluation and prediction tests."""
    out = tmp_path_factory.mktemp("tiny")
    cfg = TrainConfig(
        epochs=2,
        batch_size=8,
        crop=32,
        size=32,
        n_train=32,
        n_val=16,
        base=8,
        depth=2,
        out=str(out),
    )
    train(cfg)
    return str(out / "model.pt")
