# Phase 03 — Audio preprocessing and numerical features

The Phase 02 baseline and its direct parent were verified before work. All twelve approved artifact hashes matched. The frozen manifest reconstruction and original-file verification passed for all retained RAVDESS files. The first-id-v1 duplicate policy and test actors 07, 08, 15, 19 remain in force. Training has 448 originals from 16 speakers, validation 112 from 4, test 111 from 4. TESS remains external only. This phase performs no fitting or model evaluation.

## Waveform processing

SoundFile decodes WAV, WAVEX and AIFF into float64 full-scale units. The loader checks the byte hash for dataset files, validates the container, positive length, finite samples, sample rate from 1–192 kHz and one or two channels. Stereo is averaged samplewise, so equal channels are preserved and opposite-phase channels cancel. SciPy's polyphase FIR resampler uses a Kaiser window (beta 8.6), constant zero boundary extension and rational factors reduced by GCD. Output length is ceil(input length times 16000 / source rate). Already-16-kHz audio bypasses resampling. Synthetic tests check a 1 kHz passband tone within 0.002 RMS and a 12 kHz tone attenuated below 0.002 RMS away from boundaries. The source remains intact.

Full-scale amplitudes are preserved without peak normalization. Original peaks above 1 and at least 0.999 are flagged. The descriptive low-level criterion is a peak no larger than 0.001. Actual clipping cannot be established from one peak. Silence is retained and yields finite features.

Four-second windows at 16 kHz contain 64,000 samples and use 32,000-sample hops. A short original receives one right-zero-padded window. Longer originals receive the minimum number of regular overlapping windows needed to cover the end. Each records original ID, speaker, label, partition, source hash, variant, window index, start and exclusive end sample/time, valid samples and padding. Padding counts and valid frame lengths distinguish synthetic padding from legitimate silence.

## Augmentation

The single configured training-only variant combines bounded uniform gain within ±2 dB, 20 dB additive Gaussian noise and a deterministic positive shift of up to 50 ms. The shift adds leading samples and extends the signal to preserve every original sample. Noise is scaled by RMS to the requested SNR before a shared peak guard rescales both signal and noise to at most 0.999. Silent input remains silent with undefined SNR recorded as null. The SHA-256 derived RNG seed uses seed 42, original recording ID and variant identity; every realized parameter is recorded. This policy has no demonstrated recognition benefit.

## Spectral conventions

Frames start at zero without center padding, use a 400-sample symmetric Hann window and 160-sample hop. There are 1 + ceil((64000 - 400)/160) = 399 frames; 80 right-padding samples cover the final partial frame. The 512-point real FFT yields 257 nonnegative-frequency bins; power is squared magnitude divided by Hann energy, with no one-sided doubling. The 64 unit-peak triangular filters are linearly interpolated in Hz from HTK mel-spaced edges from 0 to 8,000 Hz. Log-Mel is the natural logarithm of mel power floored at 1e-10, referenced to unit numerical power. There is no per-recording log reference or dataset normalization.

The orthonormal type-II DCT along Mel bands yields the first 40 MFCCs (including coefficient zero). Summaries concatenate coefficient-wise means and population standard deviations, weighting each frame by its valid-sample fraction. Fully padded frames have zero weight. Partially padded frames retain their zero-padded spectrum and proportional contribution. Feature storage is float32, valid frame lengths int16. Axes are frequency/coefficient by time for log-Mel (64 × 399) and MFCC (40 × 399). The summarized MFCC vector is (80,), and valid frame lengths have shape (399,).

## Caching and lineage

Cache keys hash canonical provenance including source SHA-256, IDs, emotion, speaker, partition, augmentation realization, sample boundaries, config hashes, schema, source implementation hash, partition lock and installed numerical dependencies. Each NPZ contains numerical arrays only and is loaded with pickle disabled. A JSON receipt records array shapes and file SHA-256. A hit requires matching provenance, hash, finite arrays, shapes and dtypes. Atomic file replacement publishes arrays before receipts. A missing receipt permits recovery of interrupted publication, while a corrupted receipted file triggers an error. Each manifest is written atomically in deterministic order. Changing configuration or source identity changes the key.

Validation is permitted only with clean features after the training settings have been fixed. The Phase 03 entry point rejects test and external partitions. Future grouped cross-validation must group by speaker, with original and augmented windows on the training side of the same fold. Use only clean examples on validation-fold scoring. Fit scalers in each training fold only, and evaluate at original-recording level; correlated windows are not independent recordings. No aggregation rule was selected. Preserve the documented prior EDA exposure of actors 02 and 14 and the demographic limitations of the internal test. Acted expressions and repeated scripts constrain generalization to real calls.

## Reproduction and compatibility

Use the existing Python 3.13 environment and the commands in README. NumPy, SoundFile, Matplotlib remained installed. SciPy 1.18.1 Windows and manylinux CPython 3.13 wheels were confirmed; Librosa 1.1.0 resolved in a binary-only Windows dry run but was not installed or used. The direct SciPy implementation avoids unnecessary modelling dependencies. The EDA report title encoding was corrected only. Git's Windows line-ending and deprecated filesystem-monitor warnings are non-blocking. The prior hosted workflow warned about Node 20 actions running on Node 24; modernization is deferred.

Generated feature files, manifests and any recording-derived figures stay local and subject to publisher licensing restrictions.

## Actual generation and replay

| Group | Recordings | Windows | Padded | Short | Initial seconds | Replay seconds | NPZ bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train-clean | 448 | 530 | 448 | 366 | 126.46 | 49.30 | 89098300 |
| train-augmented | 448 | 534 | 448 | 362 | 118.43 | 33.39 | 89770740 |
| validation-clean | 112 | 122 | 112 | 102 | 27.08 | 5.01 | 20509420 |

Each initial run missed every entry and each replay hit every entry. All NPZ hashes matched their receipts. Zero invalid or nonfinite features and zero silent originals occurred. One training source had near-full-scale peak and there were no out-of-range originals. Validation was processed with the fixed settings and its feature ranges were not inspected.

- train-clean manifest SHA-256: `61470faec1c34a6ce71f5806c9eafcebbcc1d75e06b26113f9e817ff77f6c783`
- train-augmented manifest SHA-256: `2e9afc1ece7dd6b9c45b80d405389aa275b52c353cffe24e23a4b4850d7c2fa9`
- validation-clean manifest SHA-256: `51d7702e0ecb5e89bc554e8fda4392b0f0cdd259e18721a9d13571e4e907dd9d`

The full local cache entry footprint, including receipts, was 201,722,521 bytes. Summary SHA-256: `e01de70a1c83c917192d8c46b35b54e52507f3fffc2aace15db3c42d98999095`. The combined summary contains training numerical ranges, first/replay counts, and elapsed seconds (excluding initial integrity gate). All twelve approved input hashes matched again.

## Independent regeneration and final audit

All 1,186 features were recomputed from originals in a separate empty cache in the same locked environment, with zero cache hits. Exact numerical comparison of all MFCC, summarized MFCC, log-Mel and valid-frame arrays passed, including shape and dtype. Provenance, lineage, seeds and realized augmentation parameters matched for every entry. Every NPZ was byte-identical and all three manifests had identical bytes. The approved cache, dataset and partition artifacts were independently rehashed after the exercise.

| Group | Recomputed entries | Numerically identical | Byte-identical | Generation seconds |
| --- | ---: | ---: | ---: | ---: |
| train-clean | 530 | 530 | 530 | 114.68 |
| train-augmented | 534 | 534 | 534 | 110.75 |
| validation-clean | 122 | 122 | 122 | 26.39 |

The full training augmentation audit measured SNR from 19.999999999999996 to 20.000000000000004 dB across 448 recordings. The recorded common amplitude guard was applied to 11 variants and preserves the realized signal-to-noise ratio. Realized shifts ranged from 1 to 797 samples and preserve the original signal duration. The prepended synthetic samples are distinguishable via the recorded shift_samples and window boundaries. They belong to the augmented waveform, so valid-frame weights include them; ordinary right padding is separately recorded and wholly padded frames receive zero weight. The leading synthetic region contains noise after augmentation. All augmented entries' valid-frame lengths and weighted MFCC means were independently checked.

The exact raw preprocessing TOML SHA-256 is `ee22dfd5fac5aae7c0f380203753c182e8c9937897acf6aad8aef40206da657a`. Canonical feature-settings SHA-256 is `02ebf5b9af245acb0161ac0f01a7a3c5fa6102965e4965504e530c0d20ff0a1f`. Canonical approved-default settings SHA-256 is `5e650f06aa635e44de0c468fc19ad410619c61d1cbe8897ce607d3cdc7fe87e3`. Implementation SHA-256 is `da12be11fff2bfc3c9ece61a1b32c244d64b5bd863ed42c971dd4c605ab71d2a`.
