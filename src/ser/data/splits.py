"""Frozen RAVDESS partitions. Run from the repository root."""

import csv
import hashlib
import io
import json
import platform
from collections import Counter
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

from . import LABELS, ravdess
from .download import digest
from .manifest import FIELDS
from .validation import KNOWN_HASH, KNOWN_PAIR

BASE = Path("data/manifests")
LOCK = Path("configs/partitions.lock.json")
HISTORY = Path("configs/partitions.v1.lock.json")
HISTORY_SHA256 = "264f61c23ed57e24cb15bae848481c42f9245ab178288e9ce9c31c1b3bf06d6c"
OUT = Path("artifacts/eda")
SOURCE = "0597b623f51d888cc1bd121d61db453a6bebc2d1ead4896132706ddcd45bc792"
APPROVED = {
    "data/raw/ravdess/Audio_Speech_Actors_01-24.zip": (
        "5d208e01632cc3e5242106fa2af3273e6dc5239fb8143131979ac74c4aa40657"
    ),
    "data/raw/tess/TESS.zip": (
        "5e5e2b8a08c3af1724a72b3854cd1eb09678949e74dd47d1d16247df67f5e732"
    ),
    "data/manifests/tess.csv": (
        "36be6a82861eb0e24ebd31a610cc09516d197044f7335650a0dd4dc5423d12c8"
    ),
    "artifacts/data_validation/summary.json": (
        "d3382236343b0b123dacedfdf43fc1bcd3c87a9b6077105b838ae9c815165128"
    ),
    "data/manifests/ravdess.csv": SOURCE,
}
SPEAKERS = {f"ravdess:{i:02}" for i in range(1, 25)}
KEYS = ("speaker_id", "recording_id", "sha256", "decoded_sha256")
POLICY = "first-id-v1"
SEED = 42


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()


def environment():
    return {
        "python": platform.python_version(),
        **{k: version(k) for k in ("numpy", "soundfile", "matplotlib")},
    }


def verify_inputs():
    for name, h in APPROVED.items():
        require(digest(Path(name)) == h, f"Changed input {name}. Review required.")
    reports = json.loads(Path("artifacts/data_validation/summary.json").read_bytes())[
        "datasets"
    ]
    for name, count, num in [("ravdess", 672, 24), ("tess", 1600, 2)]:
        r = reports[name]
        require(
            r["status"] == "passed_with_flags"
            and not r["invalid"]
            and r["retained"] == count
            and r["speakers"] == num
            and r["manifest_sha256"] == APPROVED[f"data/manifests/{name}.csv"],
            "Stale audit",
        )
    for row in source_rows():
        require(digest(Path(row["relative_path"])) == row["sha256"], "Raw RAVDESS mismatch")


def source_rows():
    data = (BASE / "ravdess.csv").read_bytes()
    require(sha(data) == SOURCE, "Changed source manifest")
    return list(csv.DictReader(io.StringIO(data.decode())))


def check_row(row):
    require(
        row.get("dataset") == "ravdess" and row.get("dataset_role") == "development",
        "External data",
    )
    require(row.get("speaker_id") in SPEAKERS, "Unknown speaker")
    name = row["recording_id"].removeprefix("ravdess:") + ".wav"
    parsed = ravdess.parse(name)
    require(
        all(str(v) == row.get(k) for k, v in parsed.items())
        and row["relative_path"] == "data/raw/ravdess/audio/" + name,
        "Invalid metadata or path",
    )


def eligible(rows):
    rows = sorted(rows, key=lambda r: r["recording_id"])
    for row in rows:
        check_row(row)
    pair = [r for r in rows if r["recording_id"] in KNOWN_PAIR]
    require(
        len(pair) == 2
        and all(r["sha256"] == KNOWN_HASH for r in pair)
        and len({r["decoded_sha256"] for r in pair}) == 1,
        "Publisher pair changed",
    )
    keep, drop = pair
    result = [r for r in rows if r is not drop]
    for key in KEYS[1:]:
        require(len({r[key] for r in result}) == len(result), f"Unexpected duplicate {key}")
    require({r["recording_id"] for r in pair} == KNOWN_PAIR, "Pair IDs changed")
    require(
        Counter(r["emotion"] for r in result)
        == dict(zip(LABELS, [192, 191, 192, 96], strict=True)),
        "Eligibility counts changed",
    )
    return result, dict(
        group="actor07-happy-01",
        representative=keep["recording_id"],
        excluded=drop["recording_id"],
        sha256=drop["sha256"],
        decoded_sha256=drop["decoded_sha256"],
        reason="Identical publisher bytes and decoded samples",
        policy=POLICY,
    )


def original_assignment():
    ids = sorted(SPEAKERS, key=lambda s: sha(f"{SEED}:{s}".encode()))
    return {
        "train": sorted(ids[:16]),
        "validation": sorted(ids[16:20]),
        "test": sorted(ids[20:]),
    }


def publisher_gender(speaker):
    """Use the actor-number convention in the RAVDESS publication."""
    require(speaker in SPEAKERS, "Unknown RAVDESS speaker")
    return "male" if int(speaker.rsplit(":", 1)[1]) % 2 else "female"


def representation(speakers):
    counts = Counter(map(publisher_gender, speakers))
    return {gender: counts[gender] for gender in ("male", "female")}


def assignment():
    original = original_assignment()

    def rank(speaker):
        return sha(f"{SEED}:{speaker}".encode())

    # Minimize membership changes while giving validation two speakers per category.
    retained = sorted(original["validation"], key=rank)[:2]
    females = [s for s in original["train"] if publisher_gender(s) == "female"]
    validation = sorted(retained + sorted(females, key=rank)[:2])
    test = original["test"]
    train = sorted(SPEAKERS - set(validation) - set(test))
    return {"train": train, "validation": validation, "test": test}


def audit(parts, rows):
    require(set(parts) == set(assignment()), "Missing partition")
    for key in KEYS:
        groups = [{r[key] for r in part} for part in parts.values()]
        require(all(a.isdisjoint(b) for a, b in combinations(groups, 2)), f"Leakage {key}")
    flat = [r for part in parts.values() for r in part]
    require(
        sorted(flat, key=lambda r: r["recording_id"])
        == sorted(rows, key=lambda r: r["recording_id"]),
        "Incomplete or repeated assignment",
    )
    for name, part in parts.items():
        require({r["speaker_id"] for r in part} == set(assignment()[name]), "Speaker mismatch")
        require({r["emotion"] for r in part} == set(LABELS), "Missing class")


def csv_bytes(rows, fields):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def build(rows):
    history_hash = sha(HISTORY.read_bytes())
    require(history_hash == HISTORY_SHA256, "Historical partition evidence changed")
    pool, exception = eligible(rows)
    speakers = assignment()
    parts = {k: [r for r in pool if r["speaker_id"] in ids] for k, ids in speakers.items()}
    audit(parts, pool)
    files = {k: csv_bytes(v, FIELDS) for k, v in {"modeling_eligible": pool, **parts}.items()}
    files["duplicate_exclusions"] = csv_bytes([exception], list(exception))
    lock = dict(
        source_sha256=SOURCE,
        policy=POLICY,
        duplicate=exception,
        seed=SEED,
        algorithm="sha256-rank-representation-v2",
        representation={name: representation(ids) for name, ids in speakers.items()},
        amendment=dict(
            previous_lock_sha256=history_hash,
            reason="Original validation contained four male and zero female speakers",
            metadata_doi="10.1371/journal.pone.0196391",
            validation_speakers_exposed_in_prior_eda=sorted(
                set(speakers["validation"]) & set(original_assignment()["train"])
            ),
        ),
        speakers=speakers,
        config_sha256=sha(Path("configs/default.toml").read_bytes().replace(b"\r\n", b"\n")),
        counts={k: len(v) for k, v in parts.items()},
        classes={k: Counter(r["emotion"] for r in v) for k, v in parts.items()},
        hashes={k: sha(v) for k, v in files.items()},
        pairwise_overlap=dict.fromkeys(KEYS, 0),
    )
    return lock, files, parts


def freeze(outputs):
    for p, data in outputs.items():
        if p.exists():
            require(p.read_bytes() == data, f"Frozen file differs: {p}. Review required.")
    for p, data in outputs.items():
        if not p.exists():
            with p.open("xb") as f:
                f.write(data)


def create():
    verify_inputs()
    lock, files, _ = build(source_rows())
    history = json.loads(HISTORY.read_bytes())
    for name in ("test", "modeling_eligible", "duplicate_exclusions"):
        require(lock["hashes"][name] == history["hashes"][name], f"Changed {name}")
    OUT.mkdir(parents=True, exist_ok=True)
    freeze({LOCK: encode(lock), **{BASE / f"{k}.csv": v for k, v in files.items()}})
    (OUT / "partition_summary.json").write_bytes(encode(dict(lock, environment=environment())))
    print(json.dumps(lock, indent=2))


def training():
    lock, files, parts = build(source_rows())
    require(json.loads(LOCK.read_bytes()) == lock, "Frozen assignment changed")
    for k, v in files.items():
        require((BASE / f"{k}.csv").read_bytes() == v, f"Changed {k}")
    return parts["train"], lock
