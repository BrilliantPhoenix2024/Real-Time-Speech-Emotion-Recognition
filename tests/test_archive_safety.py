from zipfile import ZipFile, ZipInfo

import pytest

from ser.data.download import extract, fetch, inspect_zip


@pytest.mark.parametrize(
    "name",
    [
        "../evil.wav",
        "/evil.wav",
        r"..\evil.wav",
        "C:/evil.wav",
        "dir/../../evil.wav",
        "con.wav",
        "dir/file.wav:stream",
        "data.exe",
    ],
)
def test_reject(tmp_path, name):
    z = tmp_path / "test.zip"
    with ZipFile(z, "w") as archive:
        archive.writestr("safe.wav", b"data")
        archive.writestr(name, b"bad")
    with pytest.raises(ValueError):
        extract(z, tmp_path / "out")
    assert not (tmp_path / "evil.wav").exists() and not (tmp_path / "out").exists()


def test_link(tmp_path):
    z = tmp_path / "test.zip"
    link = ZipInfo("audio.wav")
    link.external_attr = 0o120777 << 16
    with ZipFile(z, "w") as archive:
        archive.writestr(link, b"../target")
    with pytest.raises(ValueError):
        extract(z, tmp_path / "out")


def test_repeat(tmp_path):
    z = tmp_path / "test.zip"
    with ZipFile(z, "w") as archive:
        archive.writestr("folder/audio.wav", b"original")
    out = tmp_path / "out"
    extract(z, out)
    extract(z, out)
    assert [p.read_bytes() for p in out.iterdir()] == [b"original"]
    with pytest.raises(ValueError):
        inspect_zip(z, {"audio.wav": "wrong"})


def test_incomplete(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"short")
    target = tmp_path / "download.zip"
    with pytest.raises(ValueError):
        fetch(source.as_uri(), target, inspect_zip)
    assert not target.exists() and list(tmp_path.glob("*.part"))
