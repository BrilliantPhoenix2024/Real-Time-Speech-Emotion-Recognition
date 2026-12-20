"""Phase 03 cache generation from verified frozen train and validation rows."""

import json
import tomllib
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from ser.audio.augmentation import augment
from ser.audio.preprocessing import load_audio, mono_resample, segment
from ser.config import load_config
from ser.data.splits import BASE, LOCK, build, encode, require, sha, source_rows, verify_inputs
from ser.features.cache import atomic, cached
from ser.features.spectral import extract

ROOT = Path("artifacts/features")
SETTINGS = Path("configs/preprocessing.toml")


def phase_rows(partition):
    require(partition in ("train", "validation"), "Phase 03 held-out access forbidden")
    lock, files, parts = build(source_rows())
    require(json.loads(LOCK.read_bytes()) == lock, "Frozen assignment changed")
    for name, data in files.items():
        require((BASE / f"{name}.csv").read_bytes() == data, "Frozen manifest changed")
    return parts[partition], lock


def lineage(row, partition, lock):
    require(
        partition in ("train", "validation")
        and row["dataset"] == "ravdess"
        and row["dataset_role"] == "development"
        and row["speaker_id"] in lock["speakers"][partition],
        "Invalid feature partition",
    )
    return {
        k: row[k]
        for k in (
            "recording_id",
            "speaker_id",
            "emotion",
            "emotion_id",
            "dataset",
            "dataset_role",
            "relative_path",
            "sha256",
        )
    } | {"partition": partition}


def settings():
    config = load_config(Path("configs/default.toml"))
    require(
        config["audio"]
        == dict(
            sample_rate_hz=16000,
            channels=1,
            window_seconds=4,
            hop_seconds=2,
            fft_size=512,
            frame_ms=25,
            frame_hop_ms=10,
            mfcc_count=40,
            mel_bands=64,
        )
        and config["seed"] == 42,
        "Unsupported approved audio settings",
    )
    raw = SETTINGS.read_bytes()
    s = tomllib.loads(raw.decode())
    require(
        s.keys()
        == {
            "schema",
            "amplitude",
            "floor",
            "gain_db",
            "noise_snr_db",
            "shift_ms",
            "augmentation",
        }
        and s["schema"] == 1
        and s["amplitude"] == "preserve"
        and 0 < s["floor"] < 1
        and 0 <= s["gain_db"] <= 6
        and 10 <= s["noise_snr_db"] <= 40
        and 0 <= s["shift_ms"] <= 100
        and s["augmentation"] == "gain_noise_shift",
        "Invalid preprocessing config",
    )
    return s, sha(encode(s)), sha(encode(config))


def generate(partition, variant):
    started = perf_counter()
    require(
        variant in ("clean", "augmented") and (variant == "clean" or partition == "train"),
        "Augmentation is training only",
    )
    rows, lock = phase_rows(partition)
    s, feature_hash, config_hash = settings()
    dependencies = {name: version(name) for name in ("numpy", "scipy", "soundfile")}
    implementation = sha(
        b"".join(
            p.read_bytes().replace(b"\r\n", b"\n")
            for p in sorted(
                [*Path("src/ser/audio").glob("*.py"), *Path("src/ser/features").glob("*.py")]
            )
        )
    )
    records = []
    totals = dict(
        recordings=len(rows),
        windows=0,
        padded=0,
        short_recordings=0,
        silent=0,
        near_clip=0,
        out_of_range=0,
        post_resample_silent=0,
        nonfinite_features=0,
        invalid=0,
        hits=0,
        misses=0,
        bytes=0,
    )
    ranges = {}
    for row in rows:
        meta = lineage(row, partition, lock)
        x, rate, quality = load_audio(row["relative_path"], row["sha256"])
        x = mono_resample(x, rate)
        totals["near_clip"] += quality["near_clip"]
        totals["out_of_range"] += quality["out_of_range"]
        totals["silent"] += quality["original_peak"] <= 0.001
        totals["post_resample_silent"] += bool(np.max(np.abs(x)) <= 0.001)
        aug = {"identity": "clean", "seed": None}
        if variant == "augmented":
            x, aug = augment(x, row, s, partition)
        totals["short_recordings"] += len(x) < 64000
        last = 0
        for w, window in segment(x):
            require(window["start_sample"] <= last, "Segment coverage gap")
            last = window["end_sample"]
            provenance = dict(
                meta,
                **window,
                original=quality,
                augmentation=aug,
                feature_config=feature_hash,
                preprocessing_config=config_hash,
                settings=s,
                implementation=implementation,
                dependencies=dependencies,
                partition_lock=sha(LOCK.read_bytes()),
                schema=1,
                variant=variant,
            )
            record, arrays, hit = cached(
                ROOT / "entries",
                provenance,
                lambda w=w, window=window: extract(w, window["valid_samples"], s["floor"]),
            )
            totals["hits" if hit else "misses"] += 1
            totals["windows"] += 1
            totals["padded"] += window["padded_samples"] > 0
            totals["bytes"] += (ROOT / "entries" / record["file"]).stat().st_size
            if partition == "train":
                for name, a in arrays.items():
                    lo, hi = float(a.min()), float(a.max())
                    old = ranges.get(name, (lo, hi))
                    ranges[name] = [min(lo, old[0]), max(hi, old[1])]
            records.append(record)
        require(last == len(x), "Incomplete recording coverage")
    manifest = encode(records)
    dest = ROOT / (partition + "-" + variant + ".json")
    atomic(dest, manifest)
    result = dict(
        totals,
        manifest_sha256=sha(manifest),
        ranges=ranges,
        elapsed_seconds=perf_counter() - started,
    )
    print(partition, variant, result, flush=True)
    return result


def run(partition, variant):
    verify_inputs()
    result = generate(partition, variant)
    atomic(ROOT / (partition + "-" + variant + "-summary.json"), encode(result))
