"""Validate the initial experiment settings."""

import tomllib
from pathlib import Path

FIELDS = {
    "sample_rate_hz",
    "channels",
    "window_seconds",
    "hop_seconds",
    "fft_size",
    "frame_ms",
    "frame_hop_ms",
    "mfcc_count",
    "mel_bands",
}


def load_config(path: Path) -> dict:
    """Read TOML and reject unsupported labels or inconsistent audio settings."""
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    if config.keys() != {"seed", "classes", "audio"}:
        raise ValueError("Expected seed, classes and audio")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("Expected an unsigned 32-bit seed")
    if config["classes"] != ["angry", "happy", "sad", "neutral"]:
        raise ValueError("Expected the four approved classes in canonical order")
    audio = config["audio"]
    if not isinstance(audio, dict) or audio.keys() != FIELDS:
        raise ValueError("Missing or unknown audio settings")
    if any(type(value) is not int or value <= 0 for value in audio.values()):
        raise ValueError("Audio settings must be positive integers")
    if audio["channels"] != 1 or audio["hop_seconds"] > audio["window_seconds"]:
        raise ValueError("Expected mono audio and a hop no longer than the window")
    if audio["frame_ms"] * audio["sample_rate_hz"] > 1000 * audio["fft_size"]:
        raise ValueError("FFT must accommodate a full frame")
    if audio["frame_hop_ms"] > audio["frame_ms"] or audio["mfcc_count"] > audio["mel_bands"]:
        raise ValueError("Invalid frame hop or MFCC count")
    return config
