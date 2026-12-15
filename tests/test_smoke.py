import json
import subprocess
import sys
from pathlib import Path

import pytest

import ser
from ser.config import load_config

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.toml"


def test_package():
    assert ser.__name__ == "ser"


def test_defaults():
    config = load_config(DEFAULT)
    assert config["seed"] == 42
    assert config["classes"] == ["angry", "happy", "sad", "neutral"]
    assert config["audio"] == dict(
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


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"neutral"', '"uncertain"'),
        ("512", "128"),
        ("42", "true"),
        ("channels = 1", "channels = 2"),
        ("hop_seconds = 2", "hop_seconds = 5"),
        ("mel_bands = 64", ""),
        ("16000", "0"),
    ],
)
def test_bad_settings(tmp_path, old, new):
    path = tmp_path / "invalid.toml"
    path.write_text(DEFAULT.read_text().replace(old, new))
    with pytest.raises(ValueError):
        load_config(path)


def test_cli(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "ser", str(DEFAULT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == load_config(DEFAULT)
