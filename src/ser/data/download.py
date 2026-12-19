"""Download publisher files and publish verified, flat WAV directories atomically."""

import hashlib
import json
import os
import re
import stat
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path("data/raw")
RAV = "Audio_Speech_Actors_01-24.zip"
MD5 = "bc696df654c87fed845eb13823edef8a"
BASE = "https://borealisdata.ca/api/"
DOI = ":persistentId/?persistentId=doi:10.5683/SP2/E8H2MF"
URLS = {
    "ravdess": "https://zenodo.org/records/1188976/files/" + RAV + "?download=1",
    "tess": BASE + "access/dataset/" + DOI + "&version=1.0",
}
ARCHIVES = {"ravdess": RAV, "tess": "TESS.zip"}


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def fetch(url, path, check):
    """Reuse only verified files. A failed transfer never becomes a final file."""
    if path.is_symlink():
        raise ValueError(f"linked destination: {path}")
    if path.exists():
        check(path)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as out:
        partial = Path(out.name)
        print(f"Downloading {url} to {partial.name}", flush=True)
        with urlopen(url, timeout=180) as response:
            expected = response.headers.get("Content-Length")
            while chunk := response.read(1024**2):
                out.write(chunk)
                if out.tell() > 512 * 1024**2:
                    raise ValueError("download exceeds size limit")
                print(f"\r{out.tell()} bytes", end="", flush=True)
            print()
            if expected and out.tell() != int(expected):
                raise ValueError(f"incomplete download: {partial}")
    check(partial)
    os.link(partial, path)
    partial.unlink()


def tess_checks(path):
    version = json.loads(path.read_bytes())["data"]["latestVersion"]
    if (version["versionNumber"], version["versionMinorNumber"]) != (1, 0):
        raise ValueError("review changed TESS version")
    checks = {
        x["label"]: x["dataFile"]["checksum"]["value"]
        for x in version["files"]
        if x["dataFile"]["checksum"]["type"] == "MD5"
    }
    if len(checks) != 2800 or len(version["files"]) != 2800:
        raise ValueError("unexpected TESS publisher inventory")
    # Borealis v1 uses a different filename in the batch ZIP and its catalogue.
    if checks.get("OA_bite_neutral.wav") == "bc32cdf920bb82376687fe228c56bd30":
        checks["OAF_bite_neutral.wav"] = checks.pop("OA_bite_neutral.wav")
    return checks


def members(z):
    """Allow only portable names and never use member paths for filesystem writes."""
    files = {}
    if sum(x.file_size for x in z.infolist()) > 1024**3 or len(z.infolist()) > 5000:
        raise ValueError("oversized archive")
    for x in z.infolist():
        parts = x.filename.removesuffix("/").split("/")
        if (
            x.orig_filename != x.filename
            or stat.S_ISLNK(x.external_attr >> 16)
            or any(
                not re.fullmatch(r"[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9]+)?", p)
                or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", p)
                for p in parts
            )
        ):
            raise ValueError(f"unsafe member: {x.filename}")
        if x.is_dir():
            continue
        name = parts[-1]
        if name.lower() in files or x.file_size > 16 * 1024**2:
            raise ValueError(f"duplicate or oversized member: {name}")
        files[name.lower()] = x
    return files


def inspect_zip(path, checks=None):
    if checks is None and digest(path, "md5") != MD5:
        raise ValueError(f"Zenodo MD5 mismatch: {path}")
    with zipfile.ZipFile(path) as z:
        entries = members(z)
        inventory = {}
        for x in entries.values():
            name = Path(x.filename).name
            content = z.read(x)  # verifies ZIP CRC
            if checks is not None and name == "MANIFEST.TXT":
                continue
            if not name.endswith(".wav"):
                raise ValueError(f"unexpected file: {name}")
            if checks is not None and hashlib.md5(content).hexdigest() != checks.get(name):
                raise ValueError(f"publisher MD5 mismatch: {name}")
            inventory[name] = hashlib.sha256(content).hexdigest()
        if checks is not None and inventory.keys() != checks.keys():
            raise ValueError("TESS inventory mismatch")
        return inventory


def extract(path, target):
    if target.is_symlink() or target.is_junction():
        raise ValueError("linked extraction destination")
    with zipfile.ZipFile(path) as z:
        entries = members(z)
        if target.exists():
            return  # validation compares the actual directory to the verified inventory
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "audio"
            stage.mkdir()
            for item in entries.values():
                name = Path(item.filename).name
                if name == "MANIFEST.TXT":
                    continue
                if not name.endswith(".wav"):
                    raise ValueError(f"unexpected member: {name}")
                with (stage / name).open("xb") as out:
                    out.write(z.read(item))
            stage.rename(target)


def acquire(dataset):
    folder = ROOT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    if any(p.is_symlink() or p.is_junction() for p in (folder, ROOT, ROOT.parent)):
        raise ValueError("linked data directory")
    checks = None
    if dataset == "tess":
        meta = folder / "metadata.json"
        fetch(BASE + "datasets/" + DOI, meta, tess_checks)
        checks = tess_checks(meta)
    path = folder / ARCHIVES[dataset]
    fetch(URLS[dataset], path, lambda p: inspect_zip(p, checks))
    extract(path, folder / "audio")
    print(dataset, "verified archive SHA-256", digest(path))
