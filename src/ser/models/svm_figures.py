"""Reproducible scientific figures from frozen prediction artifacts."""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ser.data import LABELS


def generate(root=Path("artifacts/svm")):
    data = json.loads((root / "search.json").read_bytes())
    results = data["results"]
    chosen = json.loads((root / "selection.json").read_bytes())
    best = next(r for r in results if r["candidate"] == chosen)
    validation = json.loads((root / "validation.json").read_bytes())
    out = root / "figures"
    out.mkdir(exist_ok=True)

    def create(title, x, y):
        fig = Figure(figsize=(8, 4.7), layout="constrained")
        ax = fig.subplots()
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        return fig, ax

    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=180)
        fig.clear()

    for field, names, title, name in [
        ("regime", ["clean", "augmented"], "Training regime comparison", "01-regimes"),
        ("kernel", ["linear", "rbf"], "Kernel comparison", "02-kernels"),
    ]:
        fig, ax = create(title, field.title(), "Pooled recording macro-F1")
        for i, k in enumerate(names):
            vals = [r["pooled"]["macro_f1"] for r in results if r["candidate"][field] == k]
            ax.scatter(
                np.linspace(i - 0.12, i + 0.12, len(vals)), vals, alpha=0.7, color="#326c95"
            )
            ax.scatter(
                i,
                max(vals),
                marker="D",
                color="#b64336",
                label="Best candidate" if i == 0 else None,
            )
        ax.set_xticks(range(len(names)), names)
        ax.legend()
        save(fig, name)
    fig, ax = create(
        "Frozen hyperparameter search", "Candidate index (per regime)", "Pooled macro-F1"
    )
    for regime, color in (("clean", "#326c95"), ("augmented", "#b64336")):
        r = [x["pooled"]["macro_f1"] for x in results if x["candidate"]["regime"] == regime]
        ax.plot(range(1, len(r) + 1), r, "o-", label=regime, color=color)
    ax.axvline(4.5, color="#888", ls="--")
    ax.legend()
    save(fig, "03-search")
    fig, ax = create("Selected SVM across speaker folds", "Scoring fold", "Recording metric")
    for key in ("accuracy", "macro_f1", "uar"):
        ax.plot(range(1, 5), [r["metrics"][key] for r in best["folds"]], "o-", label=key)
    ax.set_xticks(range(1, 5))
    ax.set_ylim(0, 1)
    ax.legend()
    save(fig, "04-folds")
    for group, m, name in (
        ("Pooled OOF", best["pooled"], "05-oof-confusion"),
        ("Validation", validation["metrics"], "06-validation-confusion"),
    ):
        fig, ax = create(group + " recording confusion", "Predicted emotion", "True emotion")
        c = np.array(m["confusion"])
        norm = c / c.sum(axis=1, keepdims=True)
        im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(4):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    f"{c[i, j]}\n{norm[i, j]:.0%}",
                    ha="center",
                    va="center",
                    color="white" if norm[i, j] > 0.55 else "black",
                )
        ax.set_xticks(range(4), LABELS)
        ax.set_yticks(range(4), LABELS)
        fig.colorbar(im, ax=ax, label="Fraction of true class")
        save(fig, name)
    fig, ax = create("Validation per-class metrics", "Emotion", "Score")
    m = validation["metrics"]
    x = np.arange(4)
    for i, k in enumerate(("precision", "recall", "f1")):
        ax.bar(x + (i - 1) * 0.25, m[k], width=0.24, label=k)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 1)
    ax.legend()
    save(fig, "07-validation-class")
    fig, ax = create("Validation class support and errors", "Emotion", "Recordings")
    support = np.array(m["support"])
    errors = support - np.diag(m["confusion"])
    ax.bar(x, support - errors, label="Correct", color="#326c95")
    ax.bar(x, errors, bottom=support - errors, label="Error", color="#b64336")
    ax.set_xticks(x, LABELS)
    ax.legend()
    save(fig, "08-validation-errors")
