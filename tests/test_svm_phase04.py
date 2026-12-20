import numpy as np
import pytest

from ser.data.splits import assignment, publisher_gender, sha
from ser.evaluation.metrics import aggregate, metrics
from ser.features.cache import cached
from ser.features.spectral import extract
from ser.models.feature_loader import load, read_entry
from ser.models.grouped_cv import folds, split, weights
from ser.models.svm import (
    candidates,
    config,
    fit,
    majority,
    predict,
    reload,
    selection,
    serialize,
)


def fixture():
    rows = []
    for speaker in ("ravdess:01", "ravdess:03"):
        for label in range(4):
            rid = f"{speaker}:{label}"
            x = np.zeros(80, dtype=np.float32)
            x[label] = 4
            rows.append(
                dict(
                    recording_id=rid,
                    speaker_id=speaker,
                    sha256=rid,
                    decoded_sha256=rid,
                    label=label,
                    x=x,
                    variant="clean",
                    partition="train",
                    window_index=0,
                )
            )
    return rows


def test_folds():
    f = folds()
    assert f == folds() and len(f) == 4 and all(len(v) == 4 for v in f)
    assert set(sum(f, [])) == set(assignment()["train"])
    assert [sum(publisher_gender(x) == "male" for x in v) for v in f] == [2, 2, 2, 1]
    assert set(sum(f, [])).isdisjoint(assignment()["test"] + assignment()["validation"])


@pytest.mark.parametrize(
    "role,variant", [("test", "clean"), ("tess", "clean"), ("validation", "augmented")]
)
def test_role(role, variant):
    with pytest.raises(ValueError, match="Unauthorized"):
        load(role, variant)


def test_loader(tmp_path):
    e, _, _ = cached(tmp_path, {"id": "fixture"}, lambda: extract(np.zeros(64000), 1))
    assert read_entry(tmp_path, e).shape == (80,)
    (tmp_path / e["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        read_entry(tmp_path, e)


def test_split():
    rows = fixture()
    extra = dict(rows[-1], variant="augmented")
    train, score = split(rows + [extra], {"ravdess:03"})
    assert len(train) == 4 and len(score) == 4 and all(r["variant"] == "clean" for r in score)


@pytest.mark.parametrize("field", ["recording_id", "sha256", "decoded_sha256"])
def test_leakage(field):
    rows = fixture()
    rows[-1][field] = rows[0][field]
    with pytest.raises(ValueError, match="Leakage"):
        split(rows, {"ravdess:03"})


def test_weights():
    r = fixture()[0]
    rows = [r, dict(r, window_index=1), dict(r, variant="augmented"), fixture()[1]]
    w = weights(rows)
    assert w.mean() == pytest.approx(1) and sum(w[:3]) == pytest.approx(w[3])
    assert sum(w[:2]) == pytest.approx(w[2])


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_fit_reload(kernel):
    rows = fixture()
    train, score = split(rows, {"ravdess:03"})
    # Shift scoring observations to show scaler cannot see them.
    score = [dict(r, x=r["x"] + 100) for r in score]
    model, _ = fit(train, dict(kernel=kernel, C=1, gamma="scale"))
    assert np.allclose(model["scale"].mean_, np.mean([r["x"] for r in train], axis=0))
    binary = serialize(model)
    assert predict(model, score) == predict(reload(binary, sha(binary)), score)
    with pytest.raises(ValueError, match="hash"):
        reload(binary, "wrong")


def test_metrics_ties():
    rows = fixture()[:4]
    rec, _ = aggregate(rows, np.zeros((4, 4)), range(4))
    m = metrics(rec)
    assert m["accuracy"] == 0.25 and m["uar"] == 0.25
    assert m["confusion"] == [[1, 0, 0, 0]] * 4
    with pytest.raises(ValueError):
        aggregate(rows, np.zeros((4, 4)), [3, 2, 1, 0])
    rows[0]["variant"] = "augmented"
    with pytest.raises(ValueError, match="Augmented"):
        aggregate(rows, np.zeros((4, 4)), range(4))


def test_reference_selection():
    rows = fixture()
    rec, _ = majority(rows[:4], rows[4:])
    assert {r["prediction"] for r in rec} == {0}
    c = candidates(config()[0])
    assert len(c) == 40
    results = [dict(candidate=x, pooled=dict(macro_f1=0.5, uar=0.5, accuracy=0.5)) for x in c]
    assert selection(results)["candidate"] == dict(
        regime="clean", kernel="linear", C=0.1, gamma=None
    )
