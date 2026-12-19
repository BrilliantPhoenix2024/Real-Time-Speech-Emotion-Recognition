"""Decode original audio without changing sample rate, channels or length."""

import hashlib
from collections import defaultdict

import numpy as np
import soundfile as sf

from .download import digest


def audio_info(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or linked recording")
    with sf.SoundFile(path) as audio:
        if audio.format not in {"WAV", "WAVEX", "AIFF"}:
            raise ValueError("unsupported format")
        rate, channels = audio.samplerate, audio.channels
        if not 1 <= channels <= 32 or not 1 <= rate <= 768000 or not audio.frames:
            raise ValueError("empty or invalid audio dimensions")
        decoded = hashlib.sha256(f"{rate}:{channels}:".encode())
        frames = 0
        for block in audio.blocks(blocksize=65536, dtype="float64", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError("nonfinite audio")
            frames += len(block)
            decoded.update(block.astype("<f8", copy=False).tobytes())
        if not frames or frames != audio.frames:
            raise ValueError("incomplete audio")
    return dict(
        container=audio.format,
        sample_rate=rate,
        channels=channels,
        number_of_samples=frames,
        duration_seconds=frames / rate,
        file_size_bytes=path.stat().st_size,
        sha256=digest(path),
        decoded_sha256=decoded.hexdigest(),
    )


# Both publisher originals are retained. Any additional match still fails the audit.
KNOWN_PAIR = {f"ravdess:03-01-03-01-02-0{i}-07" for i in (1, 2)}
KNOWN_HASH = "ad066a1993793b79c21a8c77e6d4b7dc67dd7d9053efa77e1844491e3681071c"


def duplicates(rows):
    results = {}
    for key in ("recording_id", "sha256", "decoded_sha256"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        results[key] = []
        for group in groups.values():
            if len(group) > 1:
                results[key].append([r["relative_path"] for r in group])
                for row in group:
                    known = (
                        len(group) == 2
                        and {r["recording_id"] for r in group} == KNOWN_PAIR
                        and all(r["sha256"] == KNOWN_HASH for r in group)
                    )
                    if row.get("validation_status") != "duplicate_review":
                        row["validation_status"] = (
                            "publisher_duplicate" if known else "duplicate_review"
                        )
    return results
