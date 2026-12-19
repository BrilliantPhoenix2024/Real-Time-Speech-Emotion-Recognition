from itertools import product

import pytest

from ser.data import ravdess, splits
from ser.data.validation import KNOWN_HASH, KNOWN_PAIR
from ser.eda.statistics import read_train


@pytest.fixture
def rows():
    result = []
    for actor, code, intensity, statement, rep in product(
        range(1, 25), [1, 3, 4, 5], [1, 2], [1, 2], [1, 2]
    ):
        if code == 1 and intensity == 2:
            continue
        name = f"03-01-{code:02}-{intensity:02}-{statement:02}-{rep:02}-{actor:02}.wav"
        row = {k: str(v) for k, v in ravdess.parse(name).items()}
        pair = row["recording_id"] in KNOWN_PAIR
        row.update(
            sha256=KNOWN_HASH if pair else splits.sha(name.encode()),
            decoded_sha256="same" if pair else splits.sha(name.encode()),
            relative_path="data/raw/ravdess/audio/" + name,
        )
        result.append(row)
    return result


def test_freeze_replay(rows):
    lock, files, parts = splits.build(rows)
    assert splits.build(rows[::-1]) == (lock, files, parts)
    assert lock["counts"] == {"train": 448, "validation": 112, "test": 111}
    assert splits.assignment() == splits.json.loads(splits.LOCK.read_bytes())["speakers"]
    assert sum(map(len, parts.values())) == 671
    assert lock["duplicate"]["representative"] == min(KNOWN_PAIR)
    assert lock["duplicate"]["excluded"] == max(KNOWN_PAIR)
    assert max(KNOWN_PAIR).encode() not in files["modeling_eligible"]
    assert b"\\" not in files["train"] and b"\r" not in files["train"]


@pytest.mark.parametrize("key", splits.KEYS)
def test_leakage(rows, key):
    _, _, parts = splits.build(rows)
    pool, _ = splits.eligible(rows)
    parts["test"][0][key] = parts["train"][0][key]
    with pytest.raises(ValueError, match="Leakage"):
        splits.audit(parts, pool)


@pytest.mark.parametrize("key", ["sha256", "decoded_sha256"])
def test_other_duplicate(rows, key):
    rows[0][key] = rows[1][key]
    with pytest.raises(ValueError, match="duplicate"):
        splits.eligible(rows)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("speaker_id", ""),
        ("speaker_id", "ravdess:25"),
        ("dataset_role", "external_only"),
        ("relative_path", "../x"),
        ("emotion", "fear"),
    ],
)
def test_bad_row(rows, key, bad):
    rows[0][key] = bad
    with pytest.raises(ValueError):
        splits.eligible(rows)


@pytest.mark.parametrize("part", ["test", "validation"])
def test_no_held_out_read(rows, part):
    with pytest.raises(ValueError, match="Held-out"):
        read_train(splits.build(rows)[2][part][0])


def test_external_read(rows):
    with pytest.raises(ValueError, match="External"):
        read_train(dict(rows[0], dataset="tess"))


def test_coverage(rows):
    _, _, parts = splits.build(rows)
    pool, _ = splits.eligible(rows)
    parts["train"] = [r for r in parts["train"] if r["emotion"] != "sad"]
    with pytest.raises(ValueError, match="Incomplete"):
        splits.audit(parts, pool)
    with pytest.raises(ValueError, match="Missing class"):
        splits.audit(parts, sum(parts.values(), []))


def test_changed_input(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "BASE", tmp_path)
    (tmp_path / "ravdess.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        splits.source_rows()


def test_no_overwrite(tmp_path):
    p = tmp_path / "lock"
    splits.freeze({p: b"first"})
    splits.freeze({p: b"first"})
    with pytest.raises(ValueError, match="Frozen"):
        splits.freeze({p: b"second"})
    assert p.read_bytes() == b"first"


def test_publisher_gender():
    for actor in range(1, 25):
        expected = "male" if actor % 2 else "female"
        assert splits.publisher_gender(f"ravdess:{actor:02}") == expected
    with pytest.raises(ValueError, match="Unknown"):
        splits.publisher_gender("tess:OAF")


def test_amended_assignment(rows):
    lock, files, _ = splits.build(rows)
    assert splits.build(rows[::-1])[:2] == (lock, files)
    assert lock["speakers"]["validation"] == [
        "ravdess:02",
        "ravdess:13",
        "ravdess:14",
        "ravdess:17",
    ]
    assert lock["representation"] == {
        "train": {"male": 7, "female": 9},
        "validation": {"male": 2, "female": 2},
        "test": {"male": 3, "female": 1},
    }


def test_history_and_internal_test(rows):
    history_bytes = splits.HISTORY.read_bytes()
    assert splits.sha(history_bytes) == splits.HISTORY_SHA256
    history = splits.json.loads(history_bytes)
    lock, files, _ = splits.build(rows)
    assert history["speakers"] == splits.original_assignment()
    assert (
        lock["speakers"]["test"]
        == history["speakers"]["test"]
        == ["ravdess:07", "ravdess:08", "ravdess:15", "ravdess:19"]
    )
    pool, _ = splits.eligible(rows)
    historical_test = [r for r in pool if r["speaker_id"] in history["speakers"]["test"]]
    assert files["test"] == splits.csv_bytes(historical_test, splits.FIELDS)
    assert lock["amendment"]["previous_lock_sha256"] == splits.HISTORY_SHA256


def test_reassigned_validation_audio_is_blocked(rows, monkeypatch):
    _, _, parts = splits.build(rows)
    incoming = {"ravdess:02", "ravdess:14"}
    assert incoming <= set(splits.original_assignment()["train"])

    def forbid_read(*args):
        pytest.fail("A held-out audio path was opened")

    monkeypatch.setattr(splits.Path, "read_bytes", forbid_read)
    for row in parts["validation"]:
        if row["speaker_id"] in incoming:
            with pytest.raises(ValueError, match="Held-out"):
                read_train(row)
