# Implementation roadmap

Phase 00 is complete and approved. Phase 01 is complete and approved. Both audits passed with documented flags. See the [validation report](docs/data-validation.md) for the duplicate pair and format exceptions. TESS remains external only. Phase 02 is complete and approved, including the verified speaker representation amendment. See the [training EDA report](docs/eda-report.md) and [frozen speaker assignment](configs/partitions.lock.json). Phase 03 is complete and approved, including independent feature regeneration. See the [preprocessing report](docs/preprocessing-report.md). Phase 04 is complete and approved, including the independent full SVM experiment reproduction. See the [SVM baseline report](docs/svm-report.md). Phase 05 is complete and approved, including independent CNN reproduction and documented negative class-level findings. See the [CNN scientific report](docs/cnn-report.md). Phase 06 and later phases have not started.

Policy v1 retains the lexicographically first actor 07 duplicate (repetition 01) for all modeling and evaluation. Exclude repetition 02 from eligibility before assigning speakers. Preserve both originals and the Phase 01 manifest.

| Phase | Deliverable |
| --- | --- |
| 00 | Installable package, configuration CLI, documentation, smoke tests and lightweight CI |
| 01 | Verify and ingest RAVDESS and TESS, validate integrity and produce manifests |
| 02 | Freeze speaker partitions and explore training audio |
| 03 | Test preprocessing, segmentation, training augmentation and feature caching |
| 04 | Fit and validate the grouped MFCC-SVM baseline |
| 05 | Train and validate the log-Mel CNN with checkpoints |
| 06 | Train the CNN-BiGRU and compare validation performance |
| 07 | Freeze choices and compare models on the internal test set |
| 08 | Evaluate TESS, noise, uncertainty, calibration and CPU latency |
| 09 | Build the local upload and microphone dashboard |
| 10 | Verify leakage safeguards and end-to-end reproduction |
| 11 | Deliver report, model card, demo, presentation, measured résumé claims and release |

Before each phase, review Git status, the README, this roadmap and prior approval. Identify blockers and state the plan. Follow the [research protocol](docs/protocol.md). Run pytest, Ruff and pip check, inspect changes and update this roadmap. Report evidence and request approval before staging, committing, pushing or advancing. Verify the remote hash and working tree after an approved push.
