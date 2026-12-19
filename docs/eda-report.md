# Phase 02 آ· Speaker independence and training audio

The goal is to estimate transfer to unseen actors. The unit is an original performance. The analysis below uses only the 448 frozen RAVDESS training recordings. Validation and internal test contribute structural counts only. TESS remains reserved for Phase 08.

## Provenance and eligibility

The [Phase 01 audit](data-validation.md) and [source guide](../data/README.md) identify Zenodo RAVDESS speech v1 and Borealis TESS V1. Both archive and CSV hashes and the successful JSON audit matched the approved evidence. All 1,440 extracted RAVDESS files matched their ZIP entries byte for byte. Of 672 retained files, 671 had distinct decoded hashes.

Policy `first-id-v1` keeps `ravdess:03-01-03-01-02-01-07` and excludes `ravdess:03-01-03-01-02-02-07` before assigning speakers. These happy repetitions have identical file and decoded hashes. The [lock](../configs/partitions.lock.json) records both hashes and IDs. Preserve both originals and the source CSV. Apply the same eligibility list to every model. Any new duplicate requires review.

## Frozen assignment

The original seed-42 split had no female speakers in validation. The authorized one-time amendment used the authors' actor numbering only. Odd IDs are male and even IDs are female under the [published filename convention](https://doi.org/10.1371/journal.pone.0196391). No acoustic data, model performance or test content informed the choice.

The original SHA-256 rank is computed from UTF-8 text such as `42:ravdess:01` without a newline. Keep internal test fixed. Retain the two first-ranked original validation speakers (17 and 13, using ascending hash order) and add the two first-ranked female speakers from original training (02 and 14). The remaining development speakers form training. This changes only the four memberships needed to achieve the requested representation.

| Version | Group | Actor IDs | Male / female | Angry | Happy | Sad | Neutral | Total |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Train | 01 02 03 04 05 06 09 10 12 14 16 18 20 21 22 24 | 5 / 11 | 128 | 128 | 128 | 64 | 448 |
| Original | Validation | 11 13 17 23 | 4 / 0 | 32 | 32 | 32 | 16 | 112 |
| Original | Test | 07 08 15 19 | 3 / 1 | 32 | 31 | 32 | 16 | 111 |
| Revised | Train | 01 03 04 05 06 09 10 11 12 16 18 20 21 22 23 24 | 7 / 9 | 128 | 128 | 128 | 64 | 448 |
| Revised | Validation | 02 13 14 17 | 2 / 2 | 32 | 32 | 32 | 16 | 112 |
| Revised | Test | 07 08 15 19 | 3 / 1 | 32 | 31 | 32 | 16 | 111 |

Actors 02 and 14 contributed to the original training EDA before moving to validation. Revised validation is speaker-disjoint from revised training, with prior descriptive exposure for those two speakers. Keep this limitation in downstream reports. The four-speaker internal test remains a small, demographically uneven holdout. No models have been trained.

The [original lock](../configs/partitions.v1.lock.json) is preserved byte for byte. Its generated artifacts are marked superseded under local `artifacts/eda/superseded-v1`. The current lock records the decision, publisher source, exposed actors and original lock hash. The current and original internal-test CSVs are byte-identical. All 111 test recordings passed original-file hash verification. The eligibility and duplicate-exclusion CSVs are unchanged. The union contains 671 eligible rows and every cross-partition overlap check is zero for speakers, recording IDs, original hashes and decoded hashes.

## Training observations

Each actor supplied 28 recordings, eight each for angry, happy and sad and four neutral. Neutral has normal intensity only by design. Normal and strong intensities contributed 256 and 192 recordings. Each statement and each repetition occurred 224 times. All 448 originals were 48 kHz, with 447 mono and one stereo (actor 20).

Duration equals frames per channel divided by original sample rate. SD is population standard deviation. Percentiles use linear interpolation.

| Duration (s) | Min | P5 | P25 | Median | P75 | P95 | Max | Mean | SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 3.103 | 3.248 | 3.503 | 3.704 | 3.879 | 4.371 | 5.105 | 3.725 | 0.321 |
| Angry | 3.237 | 3.337 | 3.704 | 3.887 | 4.137 | 4.426 | 5.105 | 3.907 | 0.327 |
| Happy | 3.103 | 3.237 | 3.470 | 3.620 | 3.804 | 4.137 | 4.404 | 3.647 | 0.258 |
| Neutral | 3.103 | 3.170 | 3.337 | 3.537 | 3.637 | 3.832 | 3.971 | 3.505 | 0.200 |
| Sad | 3.103 | 3.315 | 3.537 | 3.670 | 3.846 | 4.348 | 4.738 | 3.731 | 0.323 |

Peak is maximum absolute sample value. RMS is the square root of mean squared amplitude over all channels and frames. Each file contributes once to the following summaries in full-scale units.

| Measure | Minimum | Median | Mean | SD | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| PEAK | 0.006134 | 0.116425 | 0.228406 | 0.264761 | 0.999146 |
| RMS | 0.000652 | 0.011625 | 0.023679 | 0.028321 | 0.149701 |

The count at peak ≤ 0.001 was 0. The mean per-file fraction of samples with absolute amplitude at or below 0.001 was 59.67%. This includes waveform zero crossings and cannot estimate silence duration. The count at the 0.999 near-full-scale threshold was 1. This threshold alone does not establish clipping. No file was filtered.

## Local figures and interpretation

The local figures directory contains 01 emotion counts, 02 speaker group sizes, 03 actor totals, 04 actor by emotion, 05 duration histogram, 06 duration boxplots, 07 intensity, 08 waveforms, 09 mean magnitude spectra, 10 spectrograms and 11 RMS. Keep recording-derived images local pending rights review and approval.

Examples use the first recording ID per class, all actor 01, normal intensity, statement 01, repetition 01. The exact IDs are in the summary. They illustrate one actor and cannot establish general emotion signatures. Plots use channel one without changing the files. A Hann window of 1,200 samples (25 ms) and hop of 480 (10 ms) at 48 kHz require a larger transform than 512. The temporary 2,048-point FFT covers every frame. Magnitudes use one-sided Hann gain correction and 20 log10 relative to unit amplitude. Spectra average linear magnitude before conversion. Spectrograms display -100 to 0 dBFS.

## Recommendations for Phase 03

Keep the approved defaults. A four-second window covers 366 originals in full. The other 82 (18.3%) exceed it. Angry recordings are longer on average than neutral ones, so indiscriminate truncation could have class-dependent effects. Test padding and end coverage with the two-second hop, keeping windows grouped by source. Guard against learning duration or padding cues. Test mono conversion on the stereo original and anti-alias filtering before 16 kHz conversion. At 16 kHz a 25 ms frame has 400 samples and a 10 ms hop has 160, compatible with FFT 512. The 40 MFCC and 64 Mel defaults remain untested. Evaluate any level handling on training data before adopting it.

Two scripted statements, acted expression, intensity confounding and only 16 training speakers constrain transfer to spontaneous calls. These observations cannot establish recognition performance or internal emotional state.

## Reproduction

Follow the [README](../README.md) setup and Phase 01 acquisition instructions. From the repository root with the project environment active, run `python scripts/create_partitions.py` twice, then `python scripts/run_eda.py`. The partition script verifies the approved input hashes and checks existing outputs before writing missing files. A different Borealis ZIP package can change the archive and audit hashes even if its members match. Stop for review in that case. The local partition summary records runtime versions. The EDA summary records training measurements and figure names.
