"""Headless figures. No signal arrays are persisted."""

import numpy as np
from matplotlib.figure import Figure

from ser.data import LABELS
from ser.data.splits import require

COLORS = ["#ac3b32", "#d68a12", "#3468ab", "#147866"]


def spectrum(x, rate):
    frame = round(0.025 * rate)
    hop = round(0.010 * rate)
    nfft = 1 << (frame - 1).bit_length()
    require(2 < frame <= nfft and hop > 0, "Invalid FFT geometry")
    x = np.pad(x, (0, max(0, frame - len(x))))
    frames = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]
    w = np.hanning(frame)
    a = np.abs(np.fft.rfft(frames * w, nfft)) / w.sum()
    a[:, 1:-1] *= 2
    return np.fft.rfftfreq(nfft, 1 / rate), (np.arange(len(a)) * hop + frame / 2) / rate, a.T


def figures(summary, rows, signals, lock, out):
    out.mkdir(parents=True, exist_ok=True)
    names = []

    def save(fig, name):
        names.append(name + ".png")
        fig.savefig(out / names[-1], dpi=200)
        fig.clear()

    def basic(title, x, y):
        fig = Figure(figsize=(8, 4.4), layout="constrained")
        ax = fig.subplots()
        ax.set_title(title, loc="left", weight="bold", pad=14)
        ax.set(xlabel=x, ylabel=y)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        return fig, ax

    counts = summary["counts"]
    actors = list(summary["by_speaker"])
    for name, title, x, y, labels, values, colors in [
        (
            "01-emotions",
            "Training recordings by emotion",
            "Emotion",
            "Recordings",
            LABELS,
            [counts["emotion"][k] for k in LABELS],
            COLORS,
        ),
        (
            "02-partitions",
            "Independent speaker groups",
            "Partition",
            "Speakers",
            ["Train", "Validation", "Internal test"],
            [len(lock["speakers"][k]) for k in ("train", "validation", "test")],
            "#375780",
        ),
        (
            "03-speakers",
            "Training coverage by actor",
            "Actor ID",
            "Recordings",
            [s[-2:] for s in actors],
            [counts["speaker_id"][s] for s in actors],
            "#147866",
        ),
        (
            "07-intensity",
            "Training recordings by intensity",
            "Intensity",
            "Recordings",
            ["Normal", "Strong"],
            [counts["intensity"][k] for k in ("01", "02")],
            "#375780",
        ),
    ]:
        fig, ax = basic(title, x, y)
        ax.bar_label(ax.bar(labels, values, color=colors, width=0.65), padding=3)
        ax.set_ylim(0, max(values) * 1.18)
        save(fig, name)
    fig, ax = basic("Emotion coverage within training speakers", "Actor ID", "Recordings")
    bottom = np.zeros(len(actors))
    for label, c in zip(LABELS, COLORS, strict=True):
        v = [summary["by_speaker"][s][label] for s in actors]
        ax.bar([s[-2:] for s in actors], v, bottom=bottom, color=c, label=label)
        bottom += v
    ax.legend(ncols=4, frameon=False, loc="upper center")
    ax.set_ylim(0, max(bottom) * 1.25)
    save(fig, "04-speaker-emotions")
    for key, title, x, name in [
        ("duration", "Training duration", "Duration (s)", "05-duration"),
        ("rms", "Training signal level", "RMS (full-scale units)", "11-rms"),
    ]:
        fig, ax = basic(title, x, "Recordings")
        ax.hist([r[key] for r in rows], bins=24, color="#375780", edgecolor="white")
        if key == "duration":
            ax.axvline(4, color=COLORS[0], ls="--", label="4 s window")
            ax.legend()
        save(fig, name)
    fig, ax = basic("Training duration by emotion", "Emotion", "Duration (s)")
    boxes = ax.boxplot(
        [[r["duration"] for r in rows if r["emotion"] == e] for e in LABELS],
        tick_labels=LABELS,
        patch_artist=True,
        medianprops={"color": "black"},
    )
    for b, c in zip(boxes["boxes"], COLORS, strict=True):
        b.set_facecolor(c)
    save(fig, "06-duration-emotions")
    for i, title, xlabel, ylabel in [
        (8, "Waveforms", "Time (s)", "Amplitude (FS)"),
        (9, "Mean frame magnitude", "Frequency (Hz)", "Magnitude (dBFS)"),
        (10, "Spectrograms", "Time (s)", "Frequency (Hz)"),
    ]:
        fig = Figure(figsize=(10, 6), layout="constrained")
        axes = fig.subplots(2, 2, sharey=True)
        fig.suptitle(title + "  /  Training examples, channel 1", weight="bold")
        for ax, e, c in zip(axes.flat, LABELS, COLORS, strict=True):
            x, rate = signals[e]
            y = x[:, 0]
            ax.set_title(e.title(), loc="left", color=c, weight="bold")
            ax.set(xlabel=xlabel, ylabel=ylabel)
            if i == 8:
                ax.plot(np.arange(len(y)) / rate, y, color=c, lw=0.5)
            else:
                f, t, a = spectrum(y, rate)
                if i == 9:
                    ax.plot(f, 20 * np.log10(np.maximum(a.mean(axis=1), 1e-7)), color=c, lw=1)
                else:
                    image = ax.pcolormesh(
                        t,
                        f,
                        20 * np.log10(np.maximum(a, 1e-7)),
                        shading="auto",
                        cmap="magma",
                        vmin=-100,
                        vmax=0,
                    )
        if i == 10:
            fig.colorbar(image, ax=axes, label="Magnitude (dBFS)")
        save(fig, f"{i:02}-" + {8: "waveforms", 9: "spectra", 10: "spectrograms"}[i])
    return sorted(names)
