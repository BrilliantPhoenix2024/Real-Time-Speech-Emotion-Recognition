"""Seeded training-only, content-preserving waveform augmentation."""

import numpy as np

from ser.audio.preprocessing import RATE
from ser.data.splits import assignment, require, sha


def augment(x, row, settings, partition):
    require(
        partition == "train"
        and row["dataset_role"] == "development"
        and row["speaker_id"] in assignment()["train"],
        "Augmentation is training only",
    )
    identity = settings["augmentation"]
    seed = int(sha(f"42:{row['recording_id']}:{identity}".encode())[:16], 16)
    rng = np.random.default_rng(seed)
    db = float(rng.uniform(-settings["gain_db"], settings["gain_db"]))
    shift = int(rng.integers(0, round(settings["shift_ms"] * RATE / 1000) + 1))
    # Shift later, extending the recording to preserve the complete original.
    y = np.pad(x * 10 ** (db / 20), (shift, 0))
    rms = float(np.sqrt(np.mean(y * y)))
    noise = rng.standard_normal(len(y))
    noise *= rms * 10 ** (-settings["noise_snr_db"] / 20) / np.sqrt(np.mean(noise**2))
    y = y + noise
    peak = float(np.max(np.abs(y)))
    scale = min(1.0, 0.999 / peak) if peak else 1.0
    y *= scale
    require(np.isfinite(y).all() and len(y) == len(x) + shift, "Invalid augmentation")
    return y, dict(
        identity=identity,
        seed=seed,
        gain_db=db,
        shift_samples=shift,
        snr_db=settings["noise_snr_db"] if rms else None,
        peak_guard_scale=scale,
    )
