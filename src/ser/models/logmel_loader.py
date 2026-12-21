"""Verified numeric spectrograms using the approved MFCC loader's lineage checks."""

import io
import json

import numpy as np

from ser.data.splits import encode, require, sha
from ser.models.feature_loader import ROOT, load


def read_logmel(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        x = arrays["logmel"]
        valid = arrays["valid_frames"]
    require(
        x.shape == (64, 399) and x.dtype == np.float32 and np.isfinite(x).all(),
        "Invalid log-Mel tensor",
    )
    require(
        valid.shape == (399,)
        and valid.dtype == np.int16
        and np.all((0 <= valid) & (valid <= 400))
        and np.any(valid > 0),
        "Invalid frame lengths",
    )
    return x[..., None], valid


def load_logmel(partition, variant):
    rows = load(partition, variant)
    entries = json.loads((ROOT / f"{partition}-{variant}.json").read_bytes())
    for row, entry in zip(rows, entries, strict=True):
        m = entry["provenance"]
        require(
            entry["file"] == sha(encode(m)) + ".npz"
            and row["recording_id"] == m["recording_id"],
            "Cache lineage mismatch",
        )
        data = (ROOT / "entries" / entry["file"]).read_bytes()
        require(sha(data) == entry["sha256"], "Corrupted log-Mel cache")
        x, valid = read_logmel(data)
        require(
            np.array_equal(valid, np.clip(m["valid_samples"] - np.arange(399) * 160, 0, 400)),
            "Frame mask mismatch",
        )
        row["x"] = x
        row["valid"] = valid
    return rows
