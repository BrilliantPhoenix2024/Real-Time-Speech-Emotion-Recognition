# Research protocol

## Data boundaries

Verify sources, licenses, checksums, duplicates, mappings, exclusions and observed counts before reporting statistics. Keep raw recordings out of Git. Redistribution requires both license permission and explicit approval.

- [RAVDESS](https://zenodo.org/records/1188976) supplies speech-only audio for training, validation and internal testing. Retain angry, happy, sad and neutral only.
- [TESS](https://tspace.library.utoronto.ca/handle/1807/24487) is reserved exclusively for final external evaluation. Never use it to select architectures, tune, fit, calibrate or set thresholds.

Freeze speaker-disjoint partitions of original recordings before exploratory analysis or transformations. Explore training data only. Keep every window and variant with its source. Augment training data only. Fit scalers and learned transforms within each training fold, with grouped cross-validation where applicable.

## Comparison

Start from [the initial settings](../configs/default.toml). Document validation evidence for changes. Define consistent handling for short, long, silent and invalid inputs before feature extraction.

Compare an SVM on summarized MFCCs, a 2D CNN on log-Mel spectrograms and a CNN-BiGRU that retains the time axis. Document deployment criteria before comparing validation results. Use validation alone for calibration and rejection. Uncertain means abstention and never enters the training labels. Freeze decisions before testing all models on identical held-out recordings.

## Evidence

Report accuracy, macro-F1, unweighted average recall, per-class precision and recall, confusion matrices, errors, calibration, coverage versus selective error, training time and model size. Compare clean audio with fixed-seed noise at 20, 10, 5 and 0 dB SNR. Document noise sources and separate synthetic degradation from real calls.

Measure median and p95 CPU latency including preprocessing. Record hardware, runtime, batch size and warm-up. Report collection delay separately. Describe completed microphone recordings accurately and reserve live-streaming claims for demonstrated streaming.

Retain manifests, seeds, configuration versions, model hashes and run artifacts. Report failures, negative findings and limitations of transfer from acted speech.
