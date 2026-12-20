"""Canonical decision-score aggregation and recording metrics."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from ser.data.splits import require

CLASSES = [0, 1, 2, 3]


def aggregate(rows, scores, classes):
    require(
        list(classes) == CLASSES
        and scores.shape == (len(rows), 4)
        and np.isfinite(scores).all(),
        "Invalid decision scores",
    )
    groups = defaultdict(list)
    windows = []
    for r, s in zip(rows, scores, strict=True):
        require(r["variant"] == "clean", "Augmented scoring forbidden")
        pred = dict(
            recording_id=r["recording_id"],
            speaker_id=r["speaker_id"],
            label=r["label"],
            window_index=r["window_index"],
            scores=s.tolist(),
            prediction=int(np.argmax(s)),
        )
        groups[r["recording_id"]].append(pred)
        windows.append(pred)
    result = []
    for rid, items in sorted(groups.items()):
        require(len({(r["speaker_id"], r["label"]) for r in items}) == 1, "Conflicting lineage")
        values = np.mean([r["scores"] for r in items], axis=0)
        result.append(
            dict(
                recording_id=rid,
                speaker_id=items[0]["speaker_id"],
                label=items[0]["label"],
                prediction=int(np.argmax(values)),
                scores=values.tolist(),
                windows=len(items),
            )
        )
    return result, windows


def metrics(rows):
    y = [r["label"] for r in rows]
    pred = [r["prediction"] for r in rows]
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
    return dict(
        accuracy=float(accuracy_score(y, pred)),
        macro_f1=float(f.mean()),
        uar=float(r.mean()),
        precision=p.tolist(),
        recall=r.tolist(),
        f1=f.tolist(),
        support=s.tolist(),
        confusion=confusion_matrix(y, pred, labels=CLASSES).tolist(),
    )
