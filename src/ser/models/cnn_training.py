"""Nested speaker-grouped CNN protocol and deterministic experiment execution."""

import json
import platform
import tomllib
from pathlib import Path
from time import perf_counter

import numpy as np

from ser.data.splits import assignment, encode, freeze, publisher_gender, require, sha
from ser.evaluation.metrics import aggregate, metrics
from ser.models.cnn import build_model, keras, normalization, runtime, tf
from ser.models.feature_loader import verify
from ser.models.grouped_cv import split, weights
from ser.models.logmel_loader import load_logmel

CONFIG = Path("configs/cnn.toml")
FOLD_LOCK = Path("configs/cnn-folds.lock.json")
OUTER = Path("configs/svm-folds.lock.json")


def protocol():
    cfg = tomllib.loads(CONFIG.read_text())
    require(
        cfg
        == dict(
            schema=1,
            seed=42,
            epochs=12,
            patience=3,
            batch_size=32,
            learning_rate=0.001,
            dropout=0.3,
            l2=0.0001,
            threads=2,
            regimes=["clean", "augmented"],
            initial_pool=4,
            tolerance=1e-6,
        ),
        "Changed CNN config",
    )
    require(
        sha(OUTER.read_bytes())
        == "f36b46a168ed45a39405e598b31120f5ef4f002f8a1fff2d434f837c7ad20bf3",
        "Changed approved outer folds",
    )
    outer = json.loads(OUTER.read_bytes())["scoring_speakers"]
    inner = []
    for i, scoring in enumerate(outer):
        fitting = set(assignment()["train"]) - set(scoring)
        dev = []
        for gender in ("male", "female"):
            ids = [s for s in fitting if publisher_gender(s) == gender]
            dev.append(min(ids, key=lambda s: sha(f"42:{i}:{s}".encode())))
        inner.append(sorted(dev))
    lock = dict(
        schema=1,
        config_sha256=sha(encode(cfg)),
        outer_sha256=sha(OUTER.read_bytes()),
        outer=outer,
        inner=inner,
        seed=42,
    )
    freeze({FOLD_LOCK: encode(lock)})
    return cfg, lock


def tensors(rows):
    return [np.stack([r["x"] for r in rows]), np.stack([r["valid"] for r in rows])]


def scores(model, rows, batch=32):
    x = tensors(rows)
    return np.concatenate(
        [
            model([a[i : i + batch] for a in x], training=False).numpy()
            for i in range(0, len(rows), batch)
        ]
    )


def evaluate(model, rows):
    values = scores(model, rows)
    rec, win = aggregate(rows, values, range(4))
    return dict(metrics=metrics(rec), predictions=rec, windows=win, window_metrics=metrics(win))


def fit(rows, cfg, epochs, seed, dev=None, checkpoint=None):
    mean, sd = normalization(rows)
    model = build_model(mean, sd, seed, cfg["dropout"], cfg["l2"], cfg["learning_rate"])
    x = tensors(rows)
    labels = np.array([r["label"] for r in rows], dtype="int32")
    w = weights(rows).astype("float32")
    rng = np.random.default_rng(seed)
    history = []
    best = -1.0
    selected = epochs
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        ids = rng.permutation(len(rows))
        model.reset_metrics()
        for start in range(0, len(ids), cfg["batch_size"]):
            batch = ids[start : start + cfg["batch_size"]]
            result = model.train_on_batch(
                [a[batch] for a in x], labels[batch], sample_weight=w[batch], return_dict=True
            )
        loss = float(result["loss"])
        logits = scores(model, rows)
        acc = float(np.average(np.argmax(logits, axis=1) == labels, weights=w))
        require(np.isfinite(loss) and np.isfinite(logits).all(), "Nonfinite training result")
        record = dict(epoch=epoch, loss=loss, train_window_accuracy=acc)
        if dev is not None:
            v = scores(model, dev)
            rec, _ = aggregate(dev, v, range(4))
            m = metrics(rec)
            dev_loss = float(
                tf.reduce_mean(
                    keras.losses.sparse_categorical_crossentropy(
                        np.asarray([r["label"] for r in dev], dtype="int32"),
                        v,
                        from_logits=True,
                    )
                ).numpy()
            )
            record.update(
                dev_loss=dev_loss, dev_macro_f1=m["macro_f1"], dev_accuracy=m["accuracy"]
            )
            if m["macro_f1"] > best:
                best = m["macro_f1"]
                selected = epoch
                model.save(checkpoint)
        history.append(record)
        if dev is not None and epoch - selected >= cfg["patience"]:
            break
    return model, dict(
        history=history,
        selected_epoch=selected,
        seconds=perf_counter() - started,
        mean=mean.tolist(),
        sd=sd.tolist(),
        parameters=model.count_params(),
    )


def candidate(regime, clean, aug, cfg, lock, root):
    rows = clean + aug if regime == "augmented" else clean
    results = []
    pooled = []
    windows = []
    for i, (outer, inner) in enumerate(zip(lock["outer"], lock["inner"], strict=True)):
        fitting, score = split(rows, outer)
        train, dev = split(fitting, inner)
        require(
            len({r["speaker_id"] for r in train}) == 10
            and len({r["speaker_id"] for r in dev}) == 2,
            "Inner split error",
        )
        seed = 42 + i
        checkpoint = root / f"{regime}-fold{i + 1}-inner.keras"
        _, history = fit(train, cfg, cfg["epochs"], seed, dev, checkpoint)
        model, refit = fit(fitting, cfg, history["selected_epoch"], seed)
        result = evaluate(model, score)
        pooled.extend(result["predictions"])
        windows.extend(result["windows"])
        results.append(
            dict(
                fold=i + 1,
                seed=seed,
                inner=history,
                refit=refit,
                metrics=result["metrics"],
                checkpoint_sha256=sha(checkpoint.read_bytes()),
            )
        )
        print(
            regime,
            "fold",
            i + 1,
            "selected epoch",
            history["selected_epoch"],
            "macro-F1",
            result["metrics"]["macro_f1"],
            flush=True,
        )
    require(
        len(pooled) == len({r["recording_id"] for r in pooled}) == 448, "Invalid OOF coverage"
    )
    return dict(
        regime=regime,
        folds=results,
        pooled=metrics(pooled),
        predictions=pooled,
        windows=windows,
        window_metrics=metrics(windows),
        fold_stats={
            k: dict(
                mean=float(np.mean([r["metrics"][k] for r in results])),
                sd=float(np.std([r["metrics"][k] for r in results])),
            )
            for k in ("accuracy", "macro_f1", "uar")
        },
    )


def choose(results):
    return max(
        results,
        key=lambda r: (
            r["pooled"]["macro_f1"],
            r["pooled"]["uar"],
            r["pooled"]["accuracy"],
            r["regime"] == "clean",
        ),
    )


def final_fit(result, clean, aug, cfg, root):
    regime = result["regime"]
    epochs = int(
        np.floor(np.median([r["inner"]["selected_epoch"] for r in result["folds"]]) + 0.5)
    )
    rows = clean + aug if regime == "augmented" else clean
    model, history = fit(rows, cfg, epochs, 42)
    validation = load_logmel("validation", "clean")
    for k in ("speaker_id", "recording_id", "sha256", "decoded_sha256"):
        require({r[k] for r in rows}.isdisjoint(r[k] for r in validation), "Validation leakage")
    report = evaluate(model, validation)
    require(len(report["predictions"]) == 112, "Wrong validation denominator")
    path = root / "model.keras"
    model.save(path)
    restored = keras.models.load_model(path, safe_mode=True)
    difference = float(np.max(np.abs(scores(model, validation) - scores(restored, validation))))
    require(
        difference <= cfg["tolerance"]
        and evaluate(restored, validation)["predictions"] == report["predictions"],
        "Reload mismatch",
    )
    with (root / "architecture.txt").open("w") as f:
        model.summary(print_fn=lambda text: f.write(text + "\n"))
    freeze(
        {root / "normalization.json": encode({"mean": history["mean"], "sd": history["sd"]})}
    )
    return dict(
        regime=regime,
        epochs=epochs,
        history=history,
        validation=report,
        model_sha256=sha(path.read_bytes()),
        bytes=path.stat().st_size,
        reload_difference=difference,
        normalization_sha256=sha((root / "normalization.json").read_bytes()),
        trainable=sum(int(np.prod(v.shape)) for v in model.trainable_weights),
        nontrainable=sum(int(np.prod(v.shape)) for v in model.non_trainable_weights),
    )


def compare(first, second, cfg):
    require(first["regime"] == second["regime"], "Regime mismatch")
    a, b = first["folds"], second["folds"]
    require(
        [x["inner"]["selected_epoch"] for x in a] == [x["inner"]["selected_epoch"] for x in b],
        "Epoch mismatch",
    )
    for key in ("predictions", "windows"):
        require(len(first[key]) == len(second[key]), "Prediction count changed")
        for x, y in zip(first[key], second[key], strict=True):
            require(
                {k: v for k, v in x.items() if k != "scores"}
                == {k: v for k, v in y.items() if k != "scores"}
                and np.allclose(x["scores"], y["scores"], atol=cfg["tolerance"], rtol=0),
                "Reproduction mismatch",
            )


def run(out, root):
    runtime()
    verify()
    cfg, lock = protocol()
    require(not out.exists() and not root.exists(), "Existing experiment evidence")
    out.mkdir(parents=True)
    root.mkdir(parents=True)
    clean = load_logmel("train", "clean")
    aug = load_logmel("train", "augmented")
    results = [candidate(regime, clean, aug, cfg, lock, root) for regime in cfg["regimes"]]
    selected = choose(results)
    freeze(
        {
            out / "search.json": encode(results),
            out / "selection.json": encode(selected["regime"]),
        }
    )
    final = final_fit(selected, clean, aug, cfg, root)
    freeze({out / "final.json": encode(final)})
    repeat_root = root / "reproduction"
    repeat_root.mkdir()
    replay = candidate(selected["regime"], clean, aug, cfg, lock, repeat_root)
    compare(selected, replay, cfg)
    repeated = final_fit(replay, clean, aug, cfg, repeat_root)
    require(
        final["epochs"] == repeated["epochs"]
        and final["history"]["parameters"] == repeated["history"]["parameters"]
        and final["normalization_sha256"] == repeated["normalization_sha256"],
        "Final metadata mismatch",
    )
    compare(
        dict(regime=final["regime"], folds=[], **final["validation"]),
        dict(regime=repeated["regime"], folds=[], **repeated["validation"]),
        cfg,
    )
    freeze(
        {
            out / "reproduction.json": encode(
                dict(
                    candidate=replay,
                    final=repeated,
                    predictions_match=True,
                    byte_equal=final["model_sha256"] == repeated["model_sha256"],
                )
            ),
            out / "runtime.json": encode(
                dict(
                    platform=platform.platform(),
                    processor=platform.processor(),
                    python=platform.python_version(),
                    tensorflow=tf.__version__,
                    keras=keras.__version__,
                    devices=[str(x) for x in tf.config.list_physical_devices()],
                    threads=2,
                )
            ),
        }
    )
    print(
        "Selected", selected["regime"], "validation", final["validation"]["metrics"], flush=True
    )
