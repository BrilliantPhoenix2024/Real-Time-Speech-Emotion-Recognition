import soundfile as sf

from ser.data.download import digest
from ser.data.manifest import scan, write_csv


def test_repeatable_manifest(tmp_path):
    folder = tmp_path / "audio"
    folder.mkdir()
    inventory = {}
    for i, label in enumerate(["sad", "angry", "fear"]):
        p = folder / f"OAF_bar_{label}.wav"
        sf.write(p, [0.1 * i, 0.2], 16000)
        inventory[p.name] = digest(p)
    rows, report = scan("tess", folder, inventory)
    assert len(rows) == 2 and len(report["excluded"]) == 1
    assert rows == scan("tess", folder, inventory)[0]
    assert write_csv(tmp_path / "a.csv", rows) == write_csv(tmp_path / "b.csv", rows[::-1])
    assert all(r["relative_path"].startswith("data/raw/tess/") for r in rows)
    p.write_bytes(b"changed")
    assert scan("tess", folder, inventory)[1]["invalid"]
