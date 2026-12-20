"""Load only approved summarized MFCC entries and verify frozen lineage."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from ser.data.splits import APPROVED, LOCK, encode, require, sha, verify_inputs
from ser.features.pipeline import phase_rows, settings

ROOT = Path("artifacts/features")
HASHES = {
    "configs/partitions.lock.json": (
        "7c1af85c357cdaee2e82d401c07976d4c3e8468f29deca42722832d5fbb3d9df"
    ),
    "configs/partitions.v1.lock.json": (
        "264f61c23ed57e24cb15bae848481c42f9245ab178288e9ce9c31c1b3bf06d6c"
    ),
    "data/manifests/train.csv": (
        "c28ddfdacb11295b598c8107da427453e0caa2921bab8d3ae6e7a46ddd749683"
    ),
    "data/manifests/validation.csv": (
        "3db9c03f6f4757e12ca895444a0a13c17ba433daa873966461f724e465a24cf9"
    ),
    "data/manifests/test.csv": (
        "5a8cdc83186895055022f5450dc36a037ade7a4f09b459935791ddae69bd92be"
    ),
    "artifacts/eda/partition_summary.json": (
        "ffc8cd66e18f457ce3c8d0db2d03830aa8ae479d7535cd56fcf3bc1c7098ed77"
    ),
    "artifacts/eda/summary.json": (
        "87dd695acede5d81c44be175f1e81b05f42bb3f04ed7e5433c152df3186bf46e"
    ),
    "artifacts/features/train-clean.json": (
        "61470faec1c34a6ce71f5806c9eafcebbcc1d75e06b26113f9e817ff77f6c783"
    ),
    "artifacts/features/train-augmented.json": (
        "2e9afc1ece7dd6b9c45b80d405389aa275b52c353cffe24e23a4b4850d7c2fa9"
    ),
    "artifacts/features/validation-clean.json": (
        "51d7702e0ecb5e89bc554e8fda4392b0f0cdd259e18721a9d13571e4e907dd9d"
    ),
    "artifacts/features/summary.json": (
        "e01de70a1c83c917192d8c46b35b54e52507f3fffc2aace15db3c42d98999095"
    ),
    "configs/preprocessing.toml": (
        "ee22dfd5fac5aae7c0f380203753c182e8c9937897acf6aad8aef40206da657a"
    ),
}
IMPLEMENTATION = "da12be11fff2bfc3c9ece61a1b32c244d64b5bd863ed42c971dd4c605ab71d2a"
CONFIG = "02ebf5b9af245acb0161ac0f01a7a3c5fa6102965e4965504e530c0d20ff0a1f"
DEFAULT = "5e650f06aa635e44de0c468fc19ad410619c61d1cbe8897ce607d3cdc7fe87e3"
LOCK_HASH = "7c1af85c357cdaee2e82d401c07976d4c3e8468f29deca42722832d5fbb3d9df"


def verify():
    for path, expected in (APPROVED | HASHES).items():
        with open(path, "rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected, f"Changed {path}")
    verify_inputs()
    require(settings()[1:] == (CONFIG, DEFAULT), "Changed settings")
    implementation = sha(
        b"".join(
            p.read_bytes().replace(b"\r\n", b"\n")
            for p in sorted(
                [*Path("src/ser/audio").glob("*.py"), *Path("src/ser/features").glob("*.py")]
            )
        )
    )
    require(implementation == IMPLEMENTATION, "Changed feature implementation")


def read_entry(root, entry):
    meta = entry["provenance"]
    key = sha(encode(meta))
    require(entry["file"] == key + ".npz", "Invalid cache path/key")
    path = root / (key + ".npz")
    receipt = root / (key + ".json")
    require(not path.is_symlink() and not receipt.is_symlink(), "Linked cache entry")
    require(json.loads(receipt.read_bytes()) == entry, "Receipt mismatch")
    data = path.read_bytes()
    require(sha(data) == entry["sha256"], "Cache hash mismatch")
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        require(
            set(arrays.files) == {"mfcc", "logmel", "summary", "valid_frames"}, "Invalid arrays"
        )
        x = arrays["summary"]
    require(
        x.shape == (80,) and x.dtype == np.float32 and np.isfinite(x).all(), "Invalid summary"
    )
    return x


def load(partition, variant):
    require(
        partition in ("train", "validation")
        and variant in ("clean", "augmented")
        and (variant == "clean" or partition == "train"),
        "Unauthorized feature role",
    )
    rows, lock = phase_rows(partition)
    require(sha(LOCK.read_bytes()) == LOCK_HASH, "Changed frozen lock")
    source = {r["recording_id"]: r for r in rows}
    name = f"{partition}-{variant}"
    path = ROOT / (name + ".json")
    data = path.read_bytes()
    require(sha(data) == HASHES[path.as_posix()], "Unapproved feature manifest")
    entries = json.loads(data)
    expected = {"train-clean": 530, "train-augmented": 534, "validation-clean": 122}
    require(len(entries) == expected[name], "Wrong window count")
    result = []
    keys = set()
    by = {}
    for entry in entries:
        m = entry["provenance"]
        rid = m["recording_id"]
        require(rid in source, "Unknown recording")
        row = source[rid]
        require(
            all(
                m[k] == row[k]
                for k in (
                    "speaker_id",
                    "emotion",
                    "emotion_id",
                    "dataset",
                    "dataset_role",
                    "relative_path",
                    "sha256",
                )
            )
            and m["partition"] == partition
            and m["variant"] == variant,
            "Lineage mismatch",
        )
        require(
            m["feature_config"] == CONFIG
            and m["preprocessing_config"] == DEFAULT
            and m["implementation"] == IMPLEMENTATION
            and m["partition_lock"] == LOCK_HASH
            and m["schema"] == 1
            and m["dependencies"]
            == {"numpy": "2.5.5", "scipy": "1.18.1", "soundfile": "0.14.0"},
            "Incompatible features",
        )
        require(
            m["augmentation"]["identity"]
            == ("clean" if variant == "clean" else "gain_noise_shift"),
            "Incorrect augmentation identity",
        )
        key = (rid, variant, m["window_index"])
        require(key not in keys, "Duplicate window")
        keys.add(key)
        by.setdefault(rid, []).append(m)
        x = read_entry(ROOT / "entries", entry)
        result.append(
            dict(m, decoded_sha256=row["decoded_sha256"], x=x, label=int(row["emotion_id"]))
        )
    require(set(by) == set(source), "Missing original")
    for windows in by.values():
        end = 0
        for i, m in enumerate(windows):
            require(
                m["window_index"] == i
                and m["start_sample"] == i * 32000
                and m["start_sample"] <= end
                and m["end_sample"] - m["start_sample"] == m["valid_samples"]
                and 0 < m["valid_samples"] <= 64000
                and m["valid_samples"] + m["padded_samples"] == 64000,
                "Malformed coverage",
            )
            end = m["end_sample"]
    return result
