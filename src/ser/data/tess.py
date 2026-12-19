"""Toronto emotional speech set, Borealis v1."""

import re

from . import metadata


def parse(name):
    # Confirmed in the Scholaris Older talker_Neutral bundle by name and MD5.
    official_variant = name == "OA_bite_neutral.wav"
    match = re.fullmatch(
        r"(OAF|YAF)_([a-zA-Z]+)_(angry|disgust|fear|happy|neutral|ps|sad)\.wav",
        "OAF_bite_neutral.wav" if official_variant else name,
    )
    if not match:
        raise ValueError("invalid TESS filename")
    speaker, word, emotion = match.groups()
    row = metadata("tess", name, speaker, emotion)
    row["statement_id"] = word
    return row
