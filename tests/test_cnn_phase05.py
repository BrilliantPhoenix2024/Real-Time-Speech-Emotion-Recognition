import io

import numpy as np
import pytest

from ser.data.splits import assignment
from ser.models.cnn import build_model, keras, normalization
from ser.models.cnn_training import compare, fit, protocol
from ser.models.grouped_cv import weights
from ser.models.logmel_loader import load_logmel, read_logmel


def rows():
    return [
        dict(
            partition="train",
            recording_id=f"r{i}",
            variant="clean",
            x=np.ones((64, 399, 1), dtype=np.float32) * i,
            valid=np.array([400] * 20 + [0] * 379, dtype=np.int16),
            label=i,
            window_index=0,
            speaker_id=f"ravdess:{i + 1:02}",
        )
        for i in range(4)
    ]


def test_masks_and_normalization():
    r = rows()
    m, s = normalization(r)
    assert np.allclose(m, 1.5) and np.allclose(s, np.sqrt(1.25))
    for v in r:
        v["x"][:, 20:] = 99999
    assert np.array_equal(normalization(r)[0], m)
    with pytest.raises(ValueError, match="Training-only"):
        normalization([dict(r[0], partition="validation")])


def test_read_logmel():
    b = io.BytesIO()
    np.savez(
        b,
        logmel=np.zeros((64, 399), dtype="float32"),
        valid_frames=np.array([400] * 20 + [0] * 379, dtype="int16"),
    )
    x, v = read_logmel(b.getvalue())
    assert x.shape == (64, 399, 1) and v.shape == (399,)
    b = io.BytesIO()
    np.savez(
        b,
        logmel=np.zeros((64, 399), dtype="float32"),
        valid_frames=np.full(399, 401, dtype="int16"),
    )
    with pytest.raises(ValueError, match="frame"):
        read_logmel(b.getvalue())


@pytest.mark.parametrize(
    "role,variant", [("test", "clean"), ("tess", "clean"), ("validation", "augmented")]
)
def test_unapproved(role, variant):
    with pytest.raises(ValueError, match="Unauthorized"):
        load_logmel(role, variant)


def test_protocol():
    cfg, lock = protocol()
    assert cfg["seed"] == 42 and len(lock["outer"]) == 4
    for outer, inner in zip(lock["outer"], lock["inner"], strict=True):
        assert len(outer) == 4 and len(inner) == 2 and not set(outer) & set(inner)
        assert set(inner + outer) <= set(assignment()["train"])
    assert protocol() == (cfg, lock)


def test_model_training_reload(tmp_path):
    r = rows()
    m, s = normalization(r)
    model = build_model(m, s)
    x = np.stack([a["x"] for a in r])
    valid = np.stack([a["valid"] for a in r])
    y = model([x, valid], training=False).numpy()
    assert y.shape == (4, 4) and np.isfinite(y).all()
    x[:, :, 20:] = 100
    assert np.array_equal(y, model([x, valid], training=False).numpy())
    assert np.isfinite(model.train_on_batch([x, valid], np.arange(4), sample_weight=weights(r)))
    path = tmp_path / "model.keras"
    model.save(path)
    restored = keras.models.load_model(path, safe_mode=True)
    assert np.array_equal(
        model([x, valid], training=False).numpy(), restored([x, valid], training=False).numpy()
    )


def test_reproduction_comparison():
    a = dict(
        regime="clean",
        folds=[],
        predictions=[dict(prediction=1, scores=[0.0, 1.0])],
        windows=[],
    )
    compare(a, a, {"tolerance": 1e-6})
    with pytest.raises(ValueError, match="Reproduction"):
        compare(
            a, dict(a, predictions=[dict(prediction=0, scores=[0.0, 1.0])]), {"tolerance": 1e-6}
        )


def test_inner_checkpoint(tmp_path, monkeypatch):
    r = rows()
    cfg, _ = protocol()
    dev = [dict(x, recording_id="dev" + x["recording_id"], speaker_id="ravdess:23") for x in r]
    from ser.models import cnn_training

    monkeypatch.setattr(cnn_training, "metrics", lambda _: {"macro_f1": 0.5, "accuracy": 0.5})
    model, history = fit(r, dict(cfg, patience=1), 4, 42, dev, tmp_path / "best.keras")
    assert history["selected_epoch"] == 1
    assert len(history["history"]) == 2
    assert np.isfinite(history["history"][0]["dev_loss"])
    assert (tmp_path / "best.keras").is_file()
    assert model.count_params() == 27844


def test_temporal_pool_mask():
    mean = np.zeros(64, dtype="float32")
    model = build_model(mean, np.ones_like(mean))
    r = rows()[0]
    masks = keras.Model(
        model.inputs,
        [
            model.get_layer(name).output[1]
            for name in ("normalize_pool", "block_16", "block_32", "block_64")
        ],
    )
    actual = masks([r["x"][None], r["valid"][None]], training=False)
    assert [int(np.sum(v.numpy())) for v in actual] == [5, 3, 2, 1]
    assert [v.shape[2] for v in actual] == [100, 50, 25, 13]
