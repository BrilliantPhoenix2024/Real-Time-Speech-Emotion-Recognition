import pytest

from ser.data import Excluded, ravdess, tess


@pytest.mark.parametrize(
    ("code", "label", "index"),
    [("05", "angry", 0), ("03", "happy", 1), ("04", "sad", 2), ("01", "neutral", 3)],
)
def test_roles_and_mapping(code, label, index):
    r = ravdess.parse(f"03-01-{code}-01-02-01-24.wav")
    t = tess.parse(f"YAF_bar_{label}.wav")
    assert r["emotion_id"] == t["emotion_id"] == index
    assert (r["speaker_id"], t["speaker_id"]) == ("ravdess:24", "tess:YAF")
    assert r["dataset_role"] == "development" and t["dataset_role"] == "external_only"
    assert (r["intensity"], r["statement_id"], r["repetition"]) == ("01", "02", "01")
    assert t["intensity"] is None and t["repetition"] is None


def test_publisher_exception():
    r = tess.parse("OA_bite_neutral.wav")
    assert r["speaker_id"] == "tess:OAF" and r["recording_id"] == "tess:OA_bite_neutral"


@pytest.mark.parametrize(
    "name",
    [
        "03-02-03-01-01-01-01.wav",
        "01-01-03-01-01-01-01.wav",
        "02-01-03-01-01-01-01.wav",
        "03-01-02-01-01-01-01.wav",
    ],
)
def test_filtered(name):
    with pytest.raises(Excluded):
        ravdess.parse(name)


def test_tess_filter():
    with pytest.raises(Excluded):
        tess.parse("OAF_back_ps.wav")


@pytest.mark.parametrize(
    "name", ["03-01-01-02-01-01-01.wav", "03-01-04-01-01-01-25.wav", "a.wav"]
)
def test_invalid_rav(name):
    with pytest.raises(ValueError):
        ravdess.parse(name)


@pytest.mark.parametrize("name", ["OA_bar_neutral.wav", "YAF__sad.wav", "YAF_bar_bad.wav"])
def test_invalid_tess(name):
    with pytest.raises(ValueError):
        tess.parse(name)
