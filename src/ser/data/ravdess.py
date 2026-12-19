"""Zenodo RAVDESS v1 speech metadata."""

import re

from . import Excluded, metadata

EMOTIONS = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")


def parse(name):
    if not re.fullmatch(
        r"0[123]-0[12]-0[1-8]-0[12]-0[12]-0[12]-(0[1-9]|1[0-9]|2[0-4])\.wav", name
    ):
        raise ValueError("invalid RAVDESS filename")
    mode, channel, code, intensity, statement, repeat, actor = name[:-4].split("-")
    if mode != "03" or channel != "01":
        raise Excluded("not audio-only speech")
    if code == "01" and intensity != "01":
        raise ValueError("strong neutral is undefined")
    row = metadata("ravdess", name, actor, EMOTIONS[int(code) - 1])
    row.update(intensity=intensity, statement_id=statement, repetition=repeat)
    return row
