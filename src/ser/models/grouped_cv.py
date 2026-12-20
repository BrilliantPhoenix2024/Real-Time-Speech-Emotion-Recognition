"""Deterministic balanced speaker folds and explicit fitting/scoring isolation."""

from collections import Counter
from pathlib import Path

import numpy as np

from ser.data.splits import assignment, encode, freeze, publisher_gender, require, sha

FOLD_LOCK = Path("configs/svm-folds.lock.json")


def folds():
    speakers = assignment()["train"]

    def rank(s):
        return sha(f"42:{s}".encode())

    male = sorted((s for s in speakers if publisher_gender(s) == "male"), key=rank)
    female = sorted((s for s in speakers if publisher_gender(s) == "female"), key=rank)
    result = []
    for i, n in enumerate((2, 2, 2, 1)):
        start = 2 * i
        result.append(sorted(male[start : start + n] + female[start : start + 4 - n]))
    require(
        len(set(sum(result, []))) == 16 and set(sum(result, [])) == set(speakers),
        "Invalid folds",
    )
    return result


def freeze_folds(config_hash):
    lock = dict(
        schema=1,
        algorithm="seed42-sha256-publisher-category-v1",
        seed=42,
        config_sha256=config_hash,
        scoring_speakers=folds(),
    )
    freeze({FOLD_LOCK: encode(lock)})
    return lock


def split(rows, scoring):
    fit = [r for r in rows if r["speaker_id"] not in scoring]
    score = [r for r in rows if r["speaker_id"] in scoring and r["variant"] == "clean"]
    for k in ("speaker_id", "recording_id", "sha256", "decoded_sha256"):
        require({r[k] for r in fit}.isdisjoint(r[k] for r in score), f"Leakage {k}")
    require(
        fit
        and score
        and {r["label"] for r in fit} == set(range(4))
        and {r["label"] for r in score} == set(range(4)),
        "Missing class",
    )
    return fit, score


def weights(rows):
    counts = Counter((r["recording_id"], r["variant"]) for r in rows)
    variants = Counter(rid for rid, _ in counts)
    w = np.array(
        [
            1 / (variants[r["recording_id"]] * counts[r["recording_id"], r["variant"]])
            for r in rows
        ],
        dtype=float,
    )
    return w / w.mean()
