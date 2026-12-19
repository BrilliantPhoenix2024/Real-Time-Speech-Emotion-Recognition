import numpy as np
import pytest
import soundfile as sf

from ser.data.download import digest
from ser.data.manifest import scan
from ser.data.validation import KNOWN_HASH, KNOWN_PAIR, audio_info, duplicates


@pytest.mark.parametrize("kind", ["empty", "corrupt", "missing", "nan", "zero"])
def test_bad_audio(kind, tmp_path):
    path = tmp_path / "OAF_back_sad.wav"
    if kind == "empty":
        path.touch()
    if kind == "corrupt":
        path.write_bytes(b"not audio")
    if kind in {"nan", "zero"}:
        sf.write(path, [float("nan")] if kind == "nan" else np.zeros(0), 16000, subtype="FLOAT")
    rows, report = scan("tess", tmp_path, {path.name: digest(path) if path.exists() else ""})
    assert not rows and len(report["invalid"]) == 1


def test_duplicates_across_encodings(tmp_path):
    rows = []
    for i, subtype in enumerate(["PCM_16", "PCM_16", "PCM_24"]):
        p = tmp_path / f"{i}.wav"
        sf.write(p, [0.25, -0.5], 16000, subtype=subtype)
        rows.append(dict(audio_info(p), recording_id=str(i // 2), relative_path=p.name))
    groups = duplicates(rows)
    assert len(groups["sha256"][0]) == len(groups["recording_id"][0]) == 2
    assert len(groups["decoded_sha256"][0]) == 3
    assert all(r["validation_status"] == "duplicate_review" for r in rows)


def test_publisher_exception_requires_exact_hash_and_ids():
    rows = [
        dict(recording_id=k, relative_path=k, sha256=KNOWN_HASH, decoded_sha256="same")
        for k in sorted(KNOWN_PAIR)
    ]
    duplicates(rows)
    assert all(r["validation_status"] == "publisher_duplicate" for r in rows)
    rows.append(dict(rows[0], recording_id="extra"))
    duplicates(rows)
    assert all(r["validation_status"] == "duplicate_review" for r in rows)


def test_container_detection(tmp_path):
    p = tmp_path / "YAF_germ_angry.wav"
    sf.write(p, [0.25, -0.5], 24414, format="AIFF")
    before = digest(p)
    info = audio_info(p)
    assert info["container"] == "AIFF" and info["sha256"] == before == digest(p)
    assert info["number_of_samples"] == 2
