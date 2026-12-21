"""Local aggregate diagnostic figures from completed CNN experiment evidence."""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ser.data import LABELS


def generate(out=Path("artifacts/cnn")):
    results = json.loads((out / "search.json").read_bytes())
    final = json.loads((out / "final.json").read_bytes())
    selected = next(r for r in results if r["regime"] == final["regime"])
    svm = json.loads(Path("models/svm/metadata.json").read_bytes())
    dest = out / "figures"
    dest.mkdir(exist_ok=True)

    def plot(title, x, y):
        fig = Figure(figsize=(8, 4.7), layout="constrained")
        ax = fig.subplots()
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        return fig, ax

    def save(fig, name):
        fig.savefig(dest / (name + ".png"), dpi=180)
        fig.clear()

    fig = Figure(figsize=(10, 3.8), layout="constrained")
    ax = fig.subplots()
    ax.axis("off")
    layers = [
        "Input\n64×399×1",
        "Mask-weighted\n4×4 pool",
        "Conv 16\n8×50",
        "Conv 32\n4×25",
        "Conv 64\n2×13",
        "Masked mean\n64",
        "Dense + dropout\n64",
        "4 logits",
    ]
    for i, label in enumerate(layers):
        ax.text(
            (i + 0.5) / 8,
            0.5,
            label,
            ha="center",
            va="center",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="#e8f1fa", edgecolor="#326c95"),
        )
        if i < 7:
            ax.annotate(
                "",
                ((i + 1.12) / 8, 0.5),
                ((i + 0.88) / 8, 0.5),
                arrowprops={"arrowstyle": "->"},
            )
    ax.set_title("Mask-aware compact 2D CNN")
    save(fig, "01-architecture")
    for metric, dev, title, name in [
        ("loss", "dev_loss", "Training and inner-development loss", "02-loss"),
        (
            "train_window_accuracy",
            "dev_accuracy",
            "Training window and inner recording accuracy",
            "03-metric",
        ),
    ]:
        fig = Figure(figsize=(10, 6), layout="constrained")
        axes = fig.subplots(2, 2)
        for ax, fold in zip(axes.flat, selected["folds"], strict=True):
            h = fold["inner"]["history"]
            ax.plot([x["epoch"] for x in h], [x[metric] for x in h], label="Inner fitting")
            ax.plot([x["epoch"] for x in h], [x[dev] for x in h], label="Inner development")
            ax.axvline(fold["inner"]["selected_epoch"], color="#888", ls="--")
            ax.set(title=f"Outer fold {fold['fold']}", xlabel="Epoch", ylabel=title.split()[-1])
            ax.legend()
        fig.suptitle(title)
        save(fig, name)
    fig, ax = plot("Training regime comparison", "Regime", "Pooled recording macro-F1")
    ax.bar(
        [r["regime"] for r in results],
        [r["pooled"]["macro_f1"] for r in results],
        color=["#326c95", "#b64336"],
    )
    ax.set_ylim(0, 1)
    save(fig, "04-regimes")
    fig, ax = plot("Outer fold performance", "Scoring fold", "Recording metric")
    for k in ("accuracy", "macro_f1", "uar"):
        ax.plot(range(1, 5), [r["metrics"][k] for r in selected["folds"]], "o-", label=k)
    ax.set_xticks(range(1, 5))
    ax.set_ylim(0, 1)
    ax.legend()
    save(fig, "05-folds")
    val = final["validation"]["metrics"]
    for title, m, name in [
        ("Pooled OOF", selected["pooled"], "06-oof-confusion"),
        ("Separate validation", val, "07-validation-confusion"),
    ]:
        fig, ax = plot(title, "Predicted emotion", "True emotion")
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
    fig, ax = plot("Validation class metrics", "Emotion", "Score")
    x = np.arange(4)
    for i, k in enumerate(("precision", "recall", "f1")):
        ax.bar(x + (i - 1) * 0.25, val[k], width=0.24, label=k)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 1)
    ax.legend()
    save(fig, "08-class")
    fig, ax = plot("Separate validation: SVM and CNN", "Metric", "Recording score")
    x = np.arange(3)
    for i, (name, m) in enumerate((("SVM", svm["validation_metrics"]), ("CNN", val))):
        ax.bar(
            x + (i - 0.5) * 0.35,
            [m[k] for k in ("accuracy", "macro_f1", "uar")],
            width=0.34,
            label=name,
        )
    ax.set_xticks(x, ["Accuracy", "Macro-F1", "UAR"])
    ax.set_ylim(0, 1)
    ax.legend()
    save(fig, "09-svm-cnn")
    fig = Figure(figsize=(8, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    axes[0].bar(["SVM", "CNN"], [svm["bytes"], final["bytes"]])
    axes[0].set_ylabel("Serialized bytes")
    axes[1].bar(["SVM", "CNN"], [svm["fit_seconds"], final["history"]["seconds"]])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Final fit seconds (log scale)")
    fig.suptitle(
        f"Resources: CNN {final['trainable']:,} trainable parameters; SVM uses support vectors"
    )
    save(fig, "10-resources")
