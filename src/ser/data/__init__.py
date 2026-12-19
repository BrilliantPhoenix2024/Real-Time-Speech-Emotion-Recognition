"""Original corpus metadata. No split or transformation is performed."""

LABELS = ("angry", "happy", "sad", "neutral")
ROLES = {"ravdess": "development", "tess": "external_only"}


class Excluded(ValueError):
    """Recognized recording outside the approved scope."""


def metadata(dataset, name, speaker, emotion):
    if emotion not in LABELS:
        raise Excluded(f"unsupported emotion: {emotion}")
    return dict(
        recording_id=f"{dataset}:{name[:-4]}",
        dataset=dataset,
        speaker_id=f"{dataset}:{speaker}",
        emotion=emotion,
        emotion_id=LABELS.index(emotion),
        dataset_role=ROLES[dataset],
        intensity=None,
        statement_id=None,
        repetition=None,
    )
