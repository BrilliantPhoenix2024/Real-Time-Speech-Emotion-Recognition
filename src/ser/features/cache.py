"""Verified immutable numerical cache, with atomic record publication."""

import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from ser.data.splits import encode, require, sha

SHAPES = {"logmel": (64, 399), "mfcc": (40, 399), "summary": (80,), "valid_frames": (399,)}


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def validate(arrays):
    require(set(arrays) == set(SHAPES), "Unexpected cached arrays")
    for name, value in arrays.items():
        require(
            value.shape == SHAPES[name]
            and np.isfinite(value).all()
            and value.dtype == np.dtype("int16" if name == "valid_frames" else "float32"),
            "Invalid cached feature",
        )


def cached(root, metadata, compute):
    key = sha(encode(metadata))
    path = root / (key + ".npz")
    receipt = root / (key + ".json")
    if receipt.exists():
        record = json.loads(receipt.read_bytes())
        require(record["provenance"] == metadata, "Cache provenance mismatch")
        data = path.read_bytes()
        require(sha(data) == record["sha256"], "Corrupted feature cache")
        with np.load(io.BytesIO(data), allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        validate(arrays)
        return record, arrays, True
    arrays = compute()
    validate(arrays)
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    data = buffer.getvalue()
    record = dict(
        provenance=metadata,
        sha256=sha(data),
        file=path.name,
        shapes={k: list(v.shape) for k, v in arrays.items()},
    )
    atomic(path, data)
    atomic(receipt, encode(record))
    return record, arrays, False
