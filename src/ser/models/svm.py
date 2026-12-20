"""Frozen grouped search, final training and reproducibility."""

import io
import json
import platform
import tomllib
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from ser.data.splits import encode, freeze, require, sha
from ser.evaluation.metrics import aggregate, metrics
from ser.models.feature_loader import HASHES, LOCK_HASH, load, verify
from ser.models.grouped_cv import FOLD_LOCK, freeze_folds, split, weights

CONFIG = Path("configs/svm.toml")
OUT = Path("artifacts/svm")
MODEL = Path("models/svm")


def config():
    data = tomllib.loads(CONFIG.read_text())
    require(
        data
        == dict(
            schema=1,
            seed=42,
            folds=4,
            c=[0.1, 1.0, 10.0, 100.0],
            gamma=["scale", "0.001", "0.01", "0.1"],
            regimes=["clean", "augmented"],
            class_weight="none",
            sample_weight="recording_variant_balanced_mean_one",
            scaling="weighted_standard",
            aggregation="mean_ovr_canonical",
            selection="pooled_macro_f1_uar_accuracy_clean_linear_lower_c_grid_order",
            threads=1,
        ),
        "Unexpected experiment configuration",
    )
    return data, sha(encode(data))


def candidates(cfg):
    return [
        dict(regime=r, kernel=k, C=c, gamma=g)
        for r in cfg["regimes"]
        for k in ("linear", "rbf")
        for c in cfg["c"]
        for g in ([None] if k == "linear" else cfg["gamma"])
    ]


def matrix(rows):
    return np.stack([r["x"] for r in rows])


def fit(rows, params):
    require(all(r["partition"] == "train" for r in rows), "Fitting requires training")
    gamma = params["gamma"]
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel=params["kernel"],
                    C=params["C"],
                    gamma="scale" if gamma in (None, "scale") else float(gamma),
                    decision_function_shape="ovr",
                    probability=False,
                    random_state=42,
                    class_weight=None,
                ),
            ),
        ]
    )
    w = weights(rows)
    t = perf_counter()
    model.fit(
        matrix(rows), [r["label"] for r in rows], scale__sample_weight=w, svm__sample_weight=w
    )
    return model, perf_counter() - t


def predict(model, rows):
    return aggregate(rows, model.decision_function(matrix(rows)), model.classes_)


def majority(fit_rows, score_rows):
    counts = Counter({r["recording_id"]: r["label"] for r in fit_rows}.values())
    label = max(range(4), key=lambda c: (counts[c], -c))
    return aggregate(score_rows, np.tile(np.eye(4)[label], (len(score_rows), 1)), range(4))


def evaluate(candidate, clean, augmented, folds, reference=False):
    data = clean + augmented if candidate["regime"] == "augmented" else clean
    results = []
    pooled = []
    windows = []
    for i, scoring in enumerate(folds):
        train, test = split(data, scoring)
        if reference:
            rec, win = majority(train, test)
            seconds = 0.0
        else:
            model, seconds = fit(train, candidate)
            rec, win = predict(model, test)
        results.append(
            dict(
                fold=i + 1,
                scoring_speakers=scoring,
                fit_seconds=seconds,
                fit_windows=len(train),
                score_windows=len(test),
                metrics=metrics(rec),
            )
        )
        pooled.extend(rec)
        windows.extend(win)
    pooled.sort(key=lambda r: r["recording_id"])
    require(
        len(pooled)
        == len({r["recording_id"] for r in clean})
        == len({r["recording_id"] for r in pooled}),
        "OOF coverage",
    )
    names = ("accuracy", "macro_f1", "uar")
    return dict(
        candidate=candidate,
        folds=results,
        pooled=metrics(pooled),
        fold_stats={
            k: dict(
                mean=float(np.mean([r["metrics"][k] for r in results])),
                sd=float(np.std([r["metrics"][k] for r in results])),
            )
            for k in names
        },
        predictions=pooled,
        window_predictions=windows,
        window_metrics=metrics(windows),
    )


def selection(results):
    def rank(r):
        m = r["pooled"]
        c = r["candidate"]
        return (
            m["macro_f1"],
            m["uar"],
            m["accuracy"],
            c["regime"] == "clean",
            c["kernel"] == "linear",
            -c["C"],
        )

    return max(results, key=rank)


def serialize(model):
    b = io.BytesIO()
    joblib.dump(model, b, compress=3)
    return b.getvalue()


def reload(data, digest):
    require(sha(data) == digest, "Model hash mismatch")
    # Only use trusted local bytes produced by this run.
    return joblib.load(io.BytesIO(data))


def write(path, obj):
    freeze({path: encode(obj)})


def run(out=OUT, model_dir=MODEL):
    verify()
    cfg, ch = config()
    lock = freeze_folds(ch)
    folds = lock["scoring_speakers"]
    # Preserve runs rather than overwrite any prior evidence.
    out.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    require(
        not (out / "search.json").exists() and not (model_dir / "model.joblib").exists(),
        "Existing experiment evidence; use a separate run directory",
    )
    clean, aug = load("train", "clean"), load("train", "augmented")
    with threadpool_limits(limits=cfg["threads"]):
        results = []
        for i, c in enumerate(candidates(cfg)):
            result = evaluate(c, clean, aug, folds)
            results.append(result)
            print(i + 1, c, result["pooled"]["macro_f1"], flush=True)
        reference = evaluate({"regime": "clean"}, clean, aug, folds, reference=True)
        winner = selection(results)
        write(out / "search.json", dict(results=results, reference=reference))
        chosen = winner["candidate"]
        write(out / "selection.json", chosen)
        train = clean + aug if chosen["regime"] == "augmented" else clean
        final, seconds = fit(train, chosen)
        # Separate validation is first opened after the selection has been frozen.
        validation = load("validation", "clean")
        for key in ("speaker_id", "recording_id", "sha256", "decoded_sha256"):
            require(
                {r[key] for r in train}.isdisjoint(r[key] for r in validation),
                f"Final validation leakage {key}",
            )
        rec, win = predict(final, validation)
        require(len(rec) == 112, "Wrong validation denominator")
        reference_rec, _ = majority(train, validation)
        binary = serialize(final)
        digest = sha(binary)
        freeze({model_dir / "model.joblib": binary})
        require(
            predict(reload((model_dir / "model.joblib").read_bytes(), digest), validation)
            == (rec, win),
            "Reload prediction discrepancy",
        )
        again = evaluate(chosen, clean, aug, folds)
        model2, seconds2 = fit(train, chosen)
        rec2, win2 = predict(model2, validation)
        binary2 = serialize(model2)
        require(
            again["predictions"] == winner["predictions"]
            and again["window_predictions"] == winner["window_predictions"]
            and again["pooled"] == winner["pooled"]
            and (rec2, win2) == (rec, win),
            "Independent numerical recomputation discrepancy",
        )
        require(
            predict(reload(binary2, sha(binary2)), validation) == (rec, win),
            "Repeat reload discrepancy",
        )
        freeze({model_dir / "replay.joblib": binary2})
        write(
            out / "reproducibility.json",
            dict(
                replay=again,
                validation=rec2,
                validation_windows=win2,
                fit_seconds=seconds2,
                model_sha256=sha(binary2),
                byte_equal=binary == binary2,
                numeric_equal=True,
            ),
        )
        validation_report = dict(
            metrics=metrics(rec),
            predictions=rec,
            windows=win,
            window_metrics=metrics(win),
            reference=metrics(reference_rec),
        )
        write(out / "validation.json", validation_report)
        meta = dict(
            schema=1,
            model_id="mfcc-svm-v1",
            model_sha256=digest,
            bytes=len(binary),
            source_commit="da3e354baf5bf6888394ad6b5e5bda0706882856",
            feature_manifests={
                k: v for k, v in HASHES.items() if k.startswith("artifacts/features/")
            },
            partition_lock=LOCK_HASH,
            fold_sha256=sha(FOLD_LOCK.read_bytes()),
            experiment_config_sha256=ch,
            selected=chosen,
            feature_dim=80,
            classes=[0, 1, 2, 3],
            aggregation=cfg["aggregation"],
            seed=42,
            fit_seconds=seconds,
            runtime=platform.platform(),
            processor=platform.processor(),
            python=platform.python_version(),
            threads=cfg["threads"],
            versions={
                k: version(k)
                for k in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
            },
            validation_metrics=validation_report["metrics"],
            oof_metrics=winner["pooled"],
        )
        write(model_dir / "metadata.json", meta)
        print(json.dumps(meta, indent=2), flush=True)
