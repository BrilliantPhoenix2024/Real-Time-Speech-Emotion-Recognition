"""Decode, validate, resample and segment original audio."""

import io
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ser.data.splits import require, sha

RATE = 16000
WINDOW = 64000
HOP = 32000


def load_audio(path, expected_hash=None):
    path = Path(path)
    require(
        path.is_file() and not path.is_symlink() and not path.is_junction(),
        "Missing or linked audio file",
    )
    data = path.read_bytes()
    if expected_hash is not None:
        require(sha(data) == expected_hash, "Source hash mismatch")
    with sf.SoundFile(io.BytesIO(data)) as f:
        require(f.format in {"WAV", "WAVEX", "AIFF"}, "Unsupported audio format")
        rate = f.samplerate
        require(
            1000 <= rate <= 192000 and f.channels in (1, 2), "Unsupported audio layout/rate"
        )
        require(f.frames > 0, "Empty audio")
        x = f.read(dtype="float64", always_2d=True)
    require(x.size and np.isfinite(x).all(), "Nonfinite or empty audio")
    peak = float(np.max(np.abs(x)))
    return (
        x,
        rate,
        dict(
            rate=rate,
            channels=x.shape[1],
            duration=len(x) / rate,
            out_of_range=peak > 1,
            near_clip=peak >= 0.999,
            original_peak=peak,
        ),
    )


def mono_resample(x, rate):
    require(
        x.ndim == 2
        and x.shape[1] in (1, 2)
        and len(x) > 0
        and np.isfinite(x).all()
        and type(rate) is int
        and 1000 <= rate <= 192000,
        "Unsupported signal or rate",
    )
    y = x.mean(axis=1)
    if rate != RATE:
        d = math.gcd(rate, RATE)
        y = resample_poly(y, RATE // d, rate // d, window=("kaiser", 8.6), padtype="constant")
    require(
        len(y) == math.ceil(len(x) * RATE / rate) and np.isfinite(y).all(),
        "Invalid resampler output",
    )
    return y


def segment(x):
    require(x.ndim == 1 and len(x) > 0 and np.isfinite(x).all(), "Invalid waveform")
    n = 1 + math.ceil(max(0, len(x) - WINDOW) / HOP)
    for i in range(n):
        start = i * HOP
        end = min(start + WINDOW, len(x))
        count = end - start
        yield (
            np.pad(x[start:end], (0, WINDOW - count)),
            dict(
                window_index=i,
                start_sample=start,
                end_sample=end,
                start_seconds=start / RATE,
                end_seconds=end / RATE,
                valid_samples=count,
                padded_samples=WINDOW - count,
            ),
        )
