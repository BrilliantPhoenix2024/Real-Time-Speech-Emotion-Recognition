import numpy as np
import pytest

from ser.data import LABELS
from ser.data.splits import assignment
from ser.eda import statistics as stats
from ser.eda.visualization import figures, spectrum


def test_measurements():
    x = np.array([[0.0, 1.0], [0.0, -1.0]])
    m = stats.measure(x, 2)
    assert m["duration"] == 1 and m["peak"] == 1 and m["near_clip"]
    assert m["rms"] == pytest.approx(2**-0.5) and m["quiet_fraction"] == 0.5
    assert stats.describe([1, 3])["sd"] == 1
    assert stats.measure(np.zeros((10, 1)), 10)["silent"]
    with pytest.raises(ValueError):
        stats.measure(np.array([]), 10)


def test_headless(tmp_path, monkeypatch):
    x = np.zeros((4800, 2))
    x[:, 0] = np.sin(np.arange(len(x)))
    f, _, _ = spectrum(x[:, 0], 48000)
    assert len(f) == 1025
    rows = [
        dict(
            emotion=e,
            recording_id=e + str(i),
            speaker_id="ravdess:01",
            sample_rate="48000",
            channels="2",
            intensity="01",
            statement_id="01",
            repetition="01",
        )
        for e in LABELS
        for i in [2, 1]
    ]
    monkeypatch.setattr(stats, "read_train", lambda r: (x, 48000))
    s, obs, signals = stats.collect(rows)
    assert s["examples"] == stats.examples(rows[::-1]) == {e: e + "1" for e in LABELS}
    names = figures(s, obs, signals, {"speakers": assignment()}, tmp_path)
    assert len(names) == 11 and all(
        (tmp_path / n).read_bytes().startswith(b"\x89PNG") for n in names
    )
