import numpy as np
import pytest
import soundfile as sf

from ser.audio.augmentation import augment
from ser.audio.preprocessing import load_audio, mono_resample, segment
from ser.features.cache import cached
from ser.features.pipeline import phase_rows, settings
from ser.features.spectral import extract


@pytest.mark.parametrize("fmt", ["WAV", "AIFF"])
def test_decode(tmp_path, fmt):
    p = tmp_path / "audio.wav"
    sf.write(p, np.ones((100, 2)) * 0.2, 48000, format=fmt)
    x, r, m = load_audio(p)
    assert x.shape == (100, 2) and r == 48000 and m["channels"] == 2
    with pytest.raises(ValueError, match="hash"):
        load_audio(p, "bad")


@pytest.mark.parametrize("kind", ["empty", "corrupt", "missing", "nan", "channels"])
def test_invalid_audio(tmp_path, kind):
    p = tmp_path / "bad.wav"
    if kind == "empty":
        sf.write(p, np.zeros(0), 16000)
    if kind == "corrupt":
        p.write_bytes(b"bad")
    if kind == "nan":
        sf.write(p, np.array([np.nan]), 16000, subtype="FLOAT")
    if kind == "channels":
        sf.write(p, np.ones((10, 3)), 16000)
    with pytest.raises((ValueError, sf.SoundFileError)):
        load_audio(p)


def test_resample():
    t = np.arange(48000) / 48000
    tone = np.sin(2 * np.pi * 1000 * t)
    stereo = np.column_stack([tone, tone])
    y = mono_resample(stereo, 48000)
    assert len(y) == 16000 and np.sqrt(np.mean(y[100:-100] ** 2)) == pytest.approx(
        2**-0.5, abs=0.002
    )
    assert np.argmax(abs(np.fft.rfft(y))) == 1000
    assert np.max(abs(mono_resample(np.column_stack([tone, -tone]), 48000))) == 0
    high = np.sin(2 * np.pi * 12000 * t)
    assert np.sqrt(np.mean(mono_resample(high[:, None], 48000)[100:-100] ** 2)) < 0.002
    assert len(mono_resample(np.ones((11, 1)), 8000)) == 22
    a = np.ones((20, 1)) * 0.001
    assert np.array_equal(mono_resample(a, 16000), a[:, 0])


@pytest.mark.parametrize(
    ("length", "count"), [(1, 1), (64000, 1), (64001, 2), (96000, 2), (96001, 3)]
)
def test_segments(length, count):
    windows = list(segment(np.ones(length)))
    assert len(windows) == count and windows[-1][1]["end_sample"] == length
    for i, (w, m) in enumerate(windows):
        assert len(w) == 64000 and m["start_sample"] == i * 32000
        assert np.all(w[: m["valid_samples"]] == 1) and np.all(w[m["valid_samples"] :] == 0)


def test_augmentation():
    s = settings()[0]
    row = dict(recording_id="a", speaker_id="ravdess:01", dataset_role="development")
    x = np.ones(10000) * 0.01
    a, m = augment(x, row, s, "train")
    b, n = augment(x, row, s, "train")
    assert np.array_equal(a, b) and m == n and len(a) == len(x) + m["shift_samples"]
    clean = (
        np.pad(x * 10 ** (m["gain_db"] / 20), (m["shift_samples"], 0)) * m["peak_guard_scale"]
    )
    assert 20 * np.log10(np.linalg.norm(clean) / np.linalg.norm(a - clean)) == pytest.approx(20)
    assert not augment(np.zeros(10), row, s, "train")[0].any()
    with pytest.raises(ValueError):
        augment(x, row, s, "validation")
    with pytest.raises(ValueError):
        augment(x, dict(row, speaker_id="ravdess:02"), s, "train")
    assert np.max(np.abs(augment(np.ones(100) * 2, row, s, "train")[0])) <= 0.99900001


def test_features():
    w = np.zeros(64000)
    w[:1000] = np.sin(2 * np.pi * 1000 * np.arange(1000) / 16000)
    a = extract(w, 1000)
    b = extract(w, 1000)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert a["mfcc"].shape == (40, 399) and a["logmel"].shape == (64, 399)
    assert a["summary"].shape == (80,) and a["valid_frames"][-1] == 0
    assert np.allclose(
        a["summary"][:40], np.average(a["mfcc"], axis=1, weights=a["valid_frames"]), atol=1e-5
    )
    assert all(np.isfinite(v).all() for v in extract(np.zeros(64000), 1).values())


def test_cache(tmp_path):
    def c():
        return extract(np.zeros(64000), 64000)

    a, _, hit = cached(tmp_path, {"source": "a", "config": "1"}, c)
    assert not hit
    b, _, hit = cached(tmp_path, {"source": "a", "config": "1"}, c)
    assert hit and a == b
    for key in ({"source": "b", "config": "1"}, {"source": "a", "config": "2"}):
        assert not cached(tmp_path, key, c)[2]
    (tmp_path / a["file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupted"):
        cached(tmp_path, a["provenance"], c)


@pytest.mark.parametrize("partition", ["test", "tess", "external_only"])
def test_held_out(partition):
    with pytest.raises(ValueError, match="held-out"):
        phase_rows(partition)


def test_incomplete_cache(tmp_path):
    from ser.data.splits import encode, sha

    metadata = {"source": "partial"}
    key = sha(encode(metadata))
    (tmp_path / (key + ".npz")).write_bytes(b"interrupted")
    record, _, hit = cached(tmp_path, metadata, lambda: extract(np.zeros(64000), 1))
    assert not hit and (tmp_path / record["file"]).is_file()
    assert cached(tmp_path, metadata, lambda: pytest.fail("cache miss"))[2]
