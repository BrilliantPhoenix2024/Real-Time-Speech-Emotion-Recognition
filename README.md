# Real-Time Speech Emotion Recognition for Customer Support

University of Messina · Machine Learning for Multimedia Applications · Prof. Salvatore Serrano

The approved project aims to estimate angry, happy, sad and neutral vocal expressions from short speech windows. The planned local Streamlit dashboard will accept files and microphone recordings, display waveforms, spectrograms, class scores and timelines, and abstain when confidence is low.

**Phase 01** adds original-audio acquisition and integrity checks. Phase 04 adds a trained classical SVM baseline with separate validation results. Audio inference and the dashboard are pending.

## Dataset validation

After setup, run the following from the repository root.

```powershell
.\.venv\Scripts\python.exe scripts/download_datasets.py
.\.venv\Scripts\python.exe scripts/validate_datasets.py
```

See the [data guide](data/README.md) for sources, rights, checksums and recovery and the [audit report](docs/data-validation.md) for measured results. RAVDESS and external-only TESS remain separate. Phase 02 uses a separate eligibility list and frozen speaker groups.

## Phase 02 reproduction

After setup and dataset validation, run from the project root.

```powershell
.\.venv\Scripts\python.exe scripts/create_partitions.py
.\.venv\Scripts\python.exe scripts/run_eda.py
```

The first command verifies the approved archives, manifests, audit and retained RAVDESS files. It reconstructs five local CSVs in `data/manifests` and checks them against [the frozen assignment](configs/partitions.lock.json). The active assignment is the one-time speaker representation amendment. The original assignment is preserved in [the historical lock](configs/partitions.v1.lock.json). Use only revised manifests and EDA for ongoing work. The EDA report documents the earlier exposure of two validation actors. Rerun to check byte stability. Stop for review on a mismatch, including changed TESS ZIP packaging. Never replace the lock to bypass a mismatch.

The second command verifies the frozen manifests and reads training audio only. Find the partition summary, training summary and 11 local figures in `artifacts/eda`. See the [EDA report](docs/eda-report.md) for methods, results and limitations. Keep recording-derived figures local. CI uses synthetic fixtures.

## Phase 03 reproduction

Run the following using the project interpreter from the repository root.
Keep the existing approved archives and frozen partitions available.

    python scripts/generate_features.py --partition train --variant clean
    python scripts/generate_features.py --partition train --variant augmented
    python scripts/generate_features.py --partition validation --variant clean

Repeat to verify cached entries. The feature manifests and numerical NPZ files
stay local in artifacts/features. See [the preprocessing report](docs/preprocessing-report.md)
for conventions and grouped-evaluation restrictions.

## Phase 04 SVM baseline

With the approved Phase 03 features present, run from the project root using the
project interpreter.

    python scripts/train_svm.py

This executes the 40-candidate speaker-grouped search, selects using training
out-of-fold macro-F1, fits the winner, evaluates separate clean validation and
repeats the selected candidate independently. Local model and prediction outputs
are under models/svm and artifacts/svm. For a separate experiment that preserves
existing evidence, pass --run-id svm-reproduction. See the [SVM report](docs/svm-report.md).

## Phase 05 log-Mel CNN

Install the Phase 05 pinned requirements in the existing Python 3.13 environment,
then run from the project root using the approved numerical feature cache.

    python scripts/train_cnn.py --run-id cnn-v1

Use a fresh run ID to preserve prior evidence. The experiment uses the frozen
outer SVM folds and a separate inner development split for early stopping.
A selected candidate is refitted before separate clean validation. Local
models, normalizers and training evidence are stored in models/cnn-v1 and
artifacts/cnn-v1. See [the CNN report](docs/cnn-report.md).

## Quick start

From the repository root in PowerShell with 64-bit Python 3.13 on PATH, run the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ser configs/default.toml
```

The command prints the validated settings as JSON. Invalid settings produce an error and a nonzero exit code. The installed `ser` command accepts the same file argument.

## Local checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
```

GitHub Actions runs these checks and the CLI on Ubuntu with Python 3.13. No audio or training is required. Phase 02 pins NumPy, SoundFile and Matplotlib in pyproject.toml and their supporting dependencies in requirements.txt. Tests use synthetic audio. Install later analysis and modeling dependencies only in their respective phases.

## Repository guide

Keep reusable logic in `src/ser`, experiment settings in `configs`, checks in `tests` and entry points in `scripts`. Reserve `notebooks` for exploration and `app` for the dashboard. Keep datasets, model binaries and generated outputs local under `data`, `models` and `artifacts`.

Read the [research protocol](docs/protocol.md) and [implementation roadmap](ROADMAP.md) before extending the project.

Use only voluntary recordings with human review. Acted expressions cannot establish a person's internal state or performance in real calls. Exclude employee surveillance, medical diagnosis and automated consequential decisions. The application must discard recordings by default.
