# Real-Time Speech Emotion Recognition for Customer Support

University of Messina · Machine Learning for Multimedia Applications · Prof. Salvatore Serrano

The approved project aims to estimate angry, happy, sad and neutral vocal expressions from short speech windows. The planned local Streamlit dashboard will accept files and microphone recordings, display waveforms, spectrograms, class scores and timelines, and abstain when confidence is low.

**Phase 01** adds original-audio acquisition and integrity checks. Audio inference, training and the dashboard are pending.

## Dataset validation

After setup, run the following from the repository root.

```powershell
.\.venv\Scripts\python.exe scripts/download_datasets.py
.\.venv\Scripts\python.exe scripts/validate_datasets.py
```

See the [data guide](data/README.md) for sources, rights, checksums and recovery and the [audit report](docs/data-validation.md) for measured results. RAVDESS and external-only TESS remain separate. No partitions have been created.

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

GitHub Actions runs these checks and the CLI on Ubuntu with Python 3.13. No audio or training is required. Phase 01 pins NumPy and SoundFile in pyproject.toml and their supporting dependencies in requirements.txt. Tests use synthetic audio. Install later analysis and modeling dependencies only in their respective phases.

## Repository guide

Keep reusable logic in `src/ser`, experiment settings in `configs`, checks in `tests` and entry points in `scripts`. Reserve `notebooks` for exploration and `app` for the dashboard. Keep datasets, model binaries and generated outputs local under `data`, `models` and `artifacts`.

Read the [research protocol](docs/protocol.md) and [implementation roadmap](ROADMAP.md) before extending the project.

Use only voluntary recordings with human review. Acted expressions cannot establish a person's internal state or performance in real calls. Exclude employee surveillance, medical diagnosis and automated consequential decisions. The application must discard recordings by default.
