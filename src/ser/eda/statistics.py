"""Descriptive measurements on frozen training originals only."""

import io
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from ser.data import LABELS
from ser.data.splits import assignment, check_row, require, sha


def describe(x):
    a = np.asarray(x, dtype=float)
    require(a.size and np.isfinite(a).all(), "Empty or invalid data")
    return dict(
        mean=float(a.mean()),
        sd=float(a.std()),
        **{f"p{q}": float(np.percentile(a, q)) for q in (0, 5, 25, 50, 75, 95, 100)},
    )


def measure(x, rate):
    require(rate > 0 and x.size and np.isfinite(x).all(), "Invalid audio")
    peak = float(np.abs(x).max())
    return dict(
        duration=len(x) / rate,
        peak=peak,
        rms=float(np.sqrt(np.mean(x**2))),
        silent=peak <= 0.001,
        near_clip=peak >= 0.999,
        quiet_fraction=float(np.mean(np.abs(x) <= 0.001)),
    )


def read_train(row):
    check_row(row)
    require(row["speaker_id"] in assignment()["train"], "Held-out audio forbidden")
    p = Path(row["relative_path"])
    require(p.resolve() == Path.cwd() / p, "Linked audio path")
    data = p.read_bytes()
    require(sha(data) == row["sha256"], "Changed training audio")
    return sf.read(io.BytesIO(data), always_2d=True, dtype="float64")


def examples(rows):
    return {
        label: min(r["recording_id"] for r in rows if r["emotion"] == label) for label in LABELS
    }


def collect(rows):
    selected = examples(rows)
    signals = {}
    observations = []
    for r in rows:
        x, rate = read_train(r)
        label = r["emotion"]
        if r["recording_id"] == selected[label]:
            signals[label] = (x, rate)
        observations.append(dict(r, **measure(x, rate)))

    def values(key):
        return [r[key] for r in observations]

    speakers = sorted(set(values("speaker_id")))
    summary = dict(
        n=len(rows),
        speakers=len(speakers),
        examples=selected,
        counts={
            k: Counter(values(k))
            for k in (
                "emotion",
                "speaker_id",
                "sample_rate",
                "channels",
                "intensity",
                "statement_id",
                "repetition",
            )
        },
        by_speaker={
            s: Counter(r["emotion"] for r in rows if r["speaker_id"] == s) for s in speakers
        },
        distributions={
            k: describe(values(k)) for k in ("duration", "peak", "rms", "quiet_fraction")
        },
        duration_by_emotion={
            e: describe([r["duration"] for r in observations if r["emotion"] == e])
            for e in LABELS
        },
        over_four=sum(t > 4 for t in values("duration")),
        silent=sum(values("silent")),
        near_clip=sum(values("near_clip")),
    )
    return summary, observations, signals
