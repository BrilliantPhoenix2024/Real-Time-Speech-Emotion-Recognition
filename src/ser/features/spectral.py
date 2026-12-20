"""Shared explicit spectral frontend."""

import numpy as np
from scipy.fft import dct

from ser.audio.preprocessing import WINDOW
from ser.data.splits import require

FRAME = 400
STEP = 160
FFT = 512
FRAMES = 399
HANN = np.hanning(FRAME)
FREQUENCIES = np.fft.rfftfreq(FFT, 1 / 16000)


def filters():
    # HTK mel convention, linear triangular filters in Hz, unit peak.
    edges = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + 8000 / 700), 66) / 2595) - 1)
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(
        0,
        np.minimum(
            (FREQUENCIES - left) / (center - left), (right - FREQUENCIES) / (right - center)
        ),
    )


BANK = filters()


def extract(window, valid, floor=1e-10):
    require(
        window.shape == (WINDOW,)
        and 0 < valid <= WINDOW
        and np.isfinite(window).all()
        and floor > 0,
        "Invalid spectral window",
    )
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(window, (0, (FRAMES - 1) * STEP + FRAME - WINDOW)), FRAME
    )[::STEP]
    power = np.abs(np.fft.rfft(frames * HANN, FFT)) ** 2 / np.sum(HANN**2)
    mel = BANK @ power.T
    logmel = np.log(np.maximum(mel, floor))
    mfcc = dct(logmel, type=2, axis=0, norm="ortho")[:40]
    valid_frames = np.maximum(0, np.minimum(FRAME, valid - np.arange(FRAMES) * STEP))
    weights = valid_frames / FRAME
    mean = np.average(mfcc, axis=1, weights=weights)
    std = np.sqrt(np.average((mfcc - mean[:, None]) ** 2, axis=1, weights=weights))
    return dict(
        logmel=logmel.astype("float32"),
        mfcc=mfcc.astype("float32"),
        summary=np.concatenate([mean, std]).astype("float32"),
        valid_frames=valid_frames.astype("int16"),
    )
