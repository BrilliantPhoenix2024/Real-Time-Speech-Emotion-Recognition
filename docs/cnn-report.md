# Phase 05 — Mask-aware log-Mel CNN baseline

The objective is a compact numerical spectrogram classifier evaluated on the same frozen recording-level units as Phase 04. Local HEAD, origin/main and live remote matched bb8c3f2e529f25c23d876d083333c8f02938603f with the approved Phase 03 parent. All 25 approved hashes and all 1,186 cache/receipt pairs passed integrity verification. The loader reuses the audited lineage checks and opens numeric float32 log-Mel (64 × 399 × 1) plus int16 valid-frame lengths with pickle disabled. Internal-test and TESS features remain deferred.

## Runtime and configuration

Windows 10 Enterprise, Intel Core i5-8265U (4 cores, 8 logical processors), 8,265,972 KiB visible RAM, with 631,544 KiB free at the runtime smoke check. TensorFlow 2.22.0 and Keras 3.16.0 installed into the existing Python 3.13.16 environment with NumPy 2.5.5 and SciPy 1.18.1 unchanged. Both Windows and manylinux 2.27 CPython 3.13 binary wheels and transitive resolution were verified. The initial manylinux 2.28 lookup missed TensorFlow's 2.27 tag; the corrected lookup succeeded. Minimal CPU model training succeeded. TensorFlow reported only CPU. The machine lists Intel UHD 620 and NVIDIA MX110 adapters but no usable TensorFlow GPU. TensorFlow deterministic ops, seed 42 + outer fold index, seeded initialization/shuffling and dropout, two intra/inter-op threads, and disabled oneDNN and CUDA were predeclared. Cross-platform bitwise equality is untested.

The laptop resource budget motivated a single architecture, two training regimes, 12 maximum epochs and patience 3 instead of the proposed 50/8. Adam learning rate .001, batch 32, sparse categorical cross-entropy from logits, L2 .0001 on convolution and dense kernels, dropout .3. Settings and inner splits were frozen before any outer score. Initial 4 × 4 mask-weighted pooling reduces compute while preserving numerical frequency/time organization; it trades fine time-frequency resolution for feasibility.

## Architecture and mask policy

Training-only band means and SDs use per-frame validity fractions times recording-variant-balanced mean-one window weights. Fully padded frames have weight zero, fractional frames contribute proportionally, variance floor 1e-8. Transform is embedded in the model as 128 nontrainable float32 parameters. Invalid normalized samples are zeroed. The initial weighted average uses a matching temporal denominator and pads time to 400. Each 3 × 3 same-padding ReLU convolution receives masked values, masks its output, and applies 2 × 2 max pooling. Temporal masks undergo matching max pooling. A masked global mean excludes invalid final regions. Partially valid frames have fractional weights before initial pooling, then valid bins have binary support. This mitigates duration shortcuts without guaranteeing their absence.

| Layer | Output (excluding batch) | Parameters |
| --- | --- | ---: |
| Input | 64 × 399 × 1 + 399 valid lengths | 0 |
| Normalization and 4 × 4 pool | 16 × 100 × 1 | 128 |
| Conv16 + pool | 8 × 50 × 16 | 160 |
| Conv32 + pool | 4 × 25 × 32 | 4,640 |
| Conv64 + pool | 2 × 13 × 64 | 18,496 |
| Masked mean | 64 | 0 |
| Dense ReLU | 64 | 4,160 |
| Dropout | 64 | 0 |
| Logits | 4 | 260 |

27,716 trainable and 128 nontrainable parameters; total 27,844, or 111,376 bytes of float32 model weights. Optimizer state accounts for a further 55,434 parameters in the saved training model; activation and runtime memory are additional. See architecture.txt and figure 01 for layer details. No recurrence.

## Frozen nested design

Each outer fold uses the approved 12 fitting and 4 scoring speakers (112 clean scoring recordings). Inner development contains two speakers selected by ascending SHA-256 seed/fold/ID rank, one per published category. Remaining ten inner speakers fit normalization and the CNN. Clean inner recording macro-F1 selects the earliest best epoch, independent of outer scoring. The best native checkpoint is preserved. A fresh model and normalizer refit all 12 fitting speakers for the chosen epoch count before outer scoring. Both regimes share assignments. Weights allocate one equal total per original and half per variant when augmented, then normalize to mean one. Clean window logits are averaged by recording, ties use canonical class order. Scores are uncalibrated. No separate validation information is used to select the model.

| Outer fold | Scoring actors | Inner development actors |
| --- | --- | --- |
| 1 | 06, 09, 10, 21 | 12, 23 |
| 2 | 01, 03, 16, 24 | 05, 10 |
| 3 | 05, 11, 18, 20 | 03, 22 |
| 4 | 04, 12, 22, 23 | 06, 09 |

## Candidate results

| Regime | Fold | Selected inner epoch | Inner epochs run | Accuracy | Macro-F1 | UAR | Inner seconds | Refit seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 1 | 2 | 5 | 0.3036 | 0.1659 | 0.2656 | 25.51 | 7.19 |
| clean | 2 | 5 | 8 | 0.5268 | 0.4137 | 0.4609 | 16.80 | 13.73 |
| clean | 3 | 5 | 8 | 0.4821 | 0.3724 | 0.4219 | 19.58 | 12.96 |
| clean | 4 | 3 | 6 | 0.3393 | 0.2760 | 0.2969 | 15.65 | 8.08 |
| augmented | 1 | 9 | 12 | 0.5089 | 0.4002 | 0.4453 | 48.62 | 40.30 |
| augmented | 2 | 10 | 12 | 0.5625 | 0.4394 | 0.4922 | 32.28 | 29.51 |
| augmented | 3 | 10 | 12 | 0.4821 | 0.3941 | 0.4219 | 39.72 | 41.39 |
| augmented | 4 | 1 | 4 | 0.4196 | 0.2646 | 0.3672 | 19.46 | 5.63 |

| Regime | Pooled accuracy | Pooled macro-F1 | Pooled UAR | Fold macro-F1 mean ± SD |
| --- | ---: | ---: | ---: | ---: |
| clean | 0.4129 | 0.3227 | 0.3613 | 0.3070 ± 0.0956 |
| augmented | 0.4933 | 0.3810 | 0.4316 | 0.3746 ± 0.0658 |

Selection uses pooled OOF macro-F1, then UAR, accuracy, clean-only preference and stable configuration order (one architecture). The augmented regime won and the rounded median of selected epochs (9,10,10,1) is 10. Training used all 448 originals and 1,064 clean-plus-augmented windows. The separate clean validation evaluation occurred only after the selected configuration was frozen. OOF is model-selection evidence and may be optimistically biased.

### Pooled OOF

Accuracy 0.4933, macro-F1 0.3810, UAR 0.4316.

| Emotion | Precision | Recall | F1 | Support | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Angry | 0.5562 | 0.7734 | 0.6471 | 128 | 29 |
| Happy | 0.4177 | 0.2578 | 0.3188 | 128 | 95 |
| Sad | 0.4660 | 0.6953 | 0.5580 | 128 | 39 |
| Neutral | 0.0000 | 0.0000 | 0.0000 | 64 | 64 |

| True / predicted | Angry | Happy | Sad | Neutral |
| --- | ---: | ---: | ---: | ---: |
| Angry | 99 | 17 | 12 | 0 |
| Happy | 59 | 33 | 36 | 0 |
| Sad | 20 | 19 | 89 | 0 |
| Neutral | 0 | 10 | 54 | 0 |

### Separate validation

Accuracy 0.5089, macro-F1 0.4061, UAR 0.4453.

| Emotion | Precision | Recall | F1 | Support | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Angry | 0.5667 | 0.5312 | 0.5484 | 32 | 15 |
| Happy | 0.4000 | 0.4375 | 0.4179 | 32 | 18 |
| Sad | 0.5532 | 0.8125 | 0.6582 | 32 | 6 |
| Neutral | 0.0000 | 0.0000 | 0.0000 | 16 | 16 |

| True / predicted | Angry | Happy | Sad | Neutral |
| --- | ---: | ---: | ---: | ---: |
| Angry | 17 | 12 | 3 | 0 |
| Happy | 13 | 14 | 5 | 0 |
| Sad | 0 | 6 | 26 | 0 |
| Neutral | 0 | 3 | 13 | 0 |

## SVM comparison

| Set | Metric | SVM | CNN | CNN − SVM (percentage points) |
| --- | --- | ---: | ---: | ---: |
| OOF | accuracy | 0.5134 | 0.4933 | -2.01 |
| OOF | macro_f1 | 0.4948 | 0.3810 | -11.39 |
| OOF | uar | 0.4980 | 0.4316 | -6.64 |
| Validation | accuracy | 0.5089 | 0.5089 | +0.00 |
| Validation | macro_f1 | 0.4698 | 0.4061 | -6.37 |
| Validation | uar | 0.4766 | 0.4453 | -3.12 |


Validation accuracy equals the verified SVM, but the CNN has lower macro-F1 and UAR. Neutral collapse is a substantial negative result: no neutral recording was predicted by the selected CNN in pooled OOF or separate validation. Validation confused 13 neutral recordings as sad, 13 happy as angry and 12 angry as happy. Validation window accuracy was 0.5410, compared with recording accuracy 0.5089. Window scores are secondary. Correct validation predictions by actor 02,13,14,17 were 17,15,16,9 of 28 each.

Final fitting time was 47.69 seconds including epoch diagnostic forward passes; the SVM fit time was 0.05157 seconds. Native Keras artifact 390,203 bytes vs SVM 109,939 bytes; the formats include different state and neither number measures latency. Model SHA-256: df3b3f86d586a7abfe4f19c6fb3edf4c648639ad632c5c90ab62f20c5ce92274. Normalization SHA-256: 08b38afeee9cb391fb29e943cbb1d45d8308ea1b2a6ee6fc247752300326bfc5. Safe-mode native reload maximum logit difference was 0.

## Scientific boundaries and limitations

Acted speech, repeated scripted statements, small speaker cohorts, prior EDA exposure of actors 02 and 14, and demographic imbalance in internal test constrain interpretation. The CNN's neutral collapse and low pooled macro-F1 should motivate a careful predeclared Phase 06 comparison. Do not select deployment architecture now. Calibration, abstention, internal test, latency and external evaluation remain deferred. Augmentation improved the tested CNN regime but no claim is made for CNN-BiGRU or other augmentation settings.

The first run stopped during the first inner development loss because Keras required an array instead of a Python list of labels. The fix explicitly converts labels to int32 arrays. No outer scores had been computed, and architecture, folds and settings were unchanged. The failed run is retained under artifacts/cnn. The completed run uses cnn-v1. Keras emitted a deprecated reset_default_graph warning and Scikit-learn emitted its existing metric default FutureWarning. No warnings were hidden.

## Reproduction

Use the approved feature cache, existing environment and pinned requirements. Run python scripts/train_cnn.py --run-id cnn-v1 on a fresh output location, or choose another unique run ID. Generate figures with python -c "from pathlib import Path; from ser.models.cnn_figures import generate; generate(Path('artifacts/cnn-v1'))". All generated data, models and checkpoint files stay local.

## Independent reproduction and evidence

The selected augmented candidate and final model were independently reinitialized and trained in the separate local reproduction model directory using the same seeds, folds and locked configuration. Selected epochs, parameter counts, normalization, recording and window predictions, and metrics matched. The predefined absolute logit tolerance was 1e-6. Actual max differences were {'predictions': 0.0, 'windows': 0.0, 'validation_predictions': 0.0, 'validation_windows': 0.0}. Both native reloads matched predictions. Serialized file-byte equality: False. Keras containers may include save-time metadata; numerical equality is evaluated separately.

- configs/cnn.toml SHA-256: `d735df7594ae956f8e78149b21879a3f3b38e3551d7b2bc0663c9007f6f024f2`
- configs/cnn-folds.lock.json SHA-256: `32cf2e37cf47af20b3cee0f906b454af17f643f7d9e3657f8cbd75827c946824`
- artifacts/cnn-v1/search.json SHA-256: `5718ed96ccb029705730898ed658524ecf4399395403502a16191445dab190dd`
- artifacts/cnn-v1/selection.json SHA-256: `2f937e20822b50c69554b5ca9fcd7e4960e112e995be52caecf1f52ce4b8a6fd`
- artifacts/cnn-v1/final.json SHA-256: `86b2d1ffffd6a73ab0628e70981e2298fa1cb5e1a2f4943d8550c10d3df2bf34`
- artifacts/cnn-v1/reproduction.json SHA-256: `b5bf6ddda9362c5eb82237ab22992e7a4335911f3131f3e08cb81e4a332f3813`
- artifacts/cnn-v1/runtime.json SHA-256: `dc92655a212152950c73fd2785ecfeed79fd684fcae2c53080e901f1c0b324ef`
- models/cnn-v1/normalization.json SHA-256: `08b38afeee9cb391fb29e943cbb1d45d8308ea1b2a6ee6fc247752300326bfc5`
- models/cnn-v1/model.keras SHA-256: `df3b3f86d586a7abfe4f19c6fb3edf4c648639ad632c5c90ab62f20c5ce92274`
- models/cnn-v1/reproduction/model.keras SHA-256: `0807ba635443df71e3be7539fe9441c3a3baadbf54ae6631cbfb41765a9066e9`

A native archive member comparison confirmed identical model.weights.h5 bytes. Differences were confined to metadata.json save timestamps and config.json shared dtype-object IDs. The first combined test run found a missing window_index in the synthetic inner-checkpoint fixture (112 passed, one failed); corrected the fixture without modifying model or research code.

Final verification: 114 Pytest tests passed (104 prior and 10 new) in 19.51 seconds, with the three prior Scikit-learn FutureWarnings. Ruff lint and formatting passed (48 Python files), pip check found no broken requirements, configuration CLI and Git whitespace checks passed. The existing hosted workflow installs the expanded pinned requirements and runs all synthetic tests on CPU; its Phase 05 execution remains pending approval to push. All 25 preceding artifact hashes matched again.

## Final scientific acceptance

Independent recalculation verified the eight outer-fold confusion matrices and metrics, all 1,186 cache/receipt pairs, recording-balanced weights, each inner and outer normalization vector, and validated mask lengths. All approved prior artifacts remained unchanged. The selected augmented CNN produced 221 of 448 correct OOF predictions and 57 of 112 correct separate validation predictions. The unrounded augmentation macro-F1 improvement is 5.822335055515798 percentage points. Neither OOF nor separate validation contains a neutral-class prediction. Both fitting and selection results are preserved. OOF is potentially optimistic because of model selection; separate validation is distinct from untouched internal test. These results establish neither deployment readiness nor real-world customer-support performance.

The final safe-mode model reload reproduced the entire stored validation report exactly, and the independent reproduction preserved the model weights member byte for byte. All 114 local tests passed in 137.89 seconds with the three prior Scikit-learn FutureWarnings. Ruff, pip check, configuration CLI, staged whitespace review and the pinned dependency dry run passed. TensorFlow also emitted its existing CPU-instruction informational message and a Keras placeholder deprecation warning during trusted reload.

Additional local evidence hashes follow.

- models/cnn-v1/architecture.txt SHA-256: `e1b91efbad5a6798f824150987da52474647370f428b86c85e8fdcef918aefd1`
- models/cnn-v1/reproduction/normalization.json SHA-256: `08b38afeee9cb391fb29e943cbb1d45d8308ea1b2a6ee6fc247752300326bfc5`
- models/cnn-v1/augmented-fold1-inner.keras SHA-256: `d1d5a1725920bb985834ed9a02a9007b4075c93b777074e744f85e4eccc01cb4`
- models/cnn-v1/augmented-fold2-inner.keras SHA-256: `99517171375c4534d227004c3bf22c0871b5cf38d66a7b2120894b95ded667d7`
- models/cnn-v1/augmented-fold3-inner.keras SHA-256: `55d3ac3632a661dada6426c547970913afee8e4791c099c30a5c22c96a529572`
- models/cnn-v1/augmented-fold4-inner.keras SHA-256: `cb7964131b1ef8095defd85906cafb9118def183675b994007c091f71f48abcb`
- models/cnn-v1/clean-fold1-inner.keras SHA-256: `16c3279faecb755e7ea6ab65495686c585cb5621965a83076f331da15a4ea131`
- models/cnn-v1/clean-fold2-inner.keras SHA-256: `daaf665fc331d023937e4a52f4ec4a67090c76d005cafad8f47bad07ef3acda7`
- models/cnn-v1/clean-fold3-inner.keras SHA-256: `179df937bda5be020b4f6f2671ceeb314d203cc40af56740c563421f379a27a1`
- models/cnn-v1/clean-fold4-inner.keras SHA-256: `4f7713bf426e69f70048587732805d4d44e521c6ccf85336e05bb85c16f52faa`
- models/cnn-v1/reproduction/augmented-fold1-inner.keras SHA-256: `6a1b3a8c972b020e079434bf3c5f4c7f3656555b788762504b99536bc49eb80e`
- models/cnn-v1/reproduction/augmented-fold2-inner.keras SHA-256: `4b08d3c06ffa38a4ddb450ad27ae62330a493aead66ffcd876b0fb7ade0364dd`
- models/cnn-v1/reproduction/augmented-fold3-inner.keras SHA-256: `bc353940dff098e237b85314ff865214e965dafdade57913bcea983e281d9d72`
- models/cnn-v1/reproduction/augmented-fold4-inner.keras SHA-256: `87bfd580fb2e0da88b0a98e365d7bf156c39820e61774de12c3b80cb4773a78c`
- artifacts/cnn-v1/figures/01-architecture.png SHA-256: `ee358c4958951abb2df8cc6f5ce257ef693a196633791cde180048b017094dcf`
- artifacts/cnn-v1/figures/02-loss.png SHA-256: `17ff99be617473c33f99f0141cf109318838ef190525ea3ba3d4716794813912`
- artifacts/cnn-v1/figures/03-metric.png SHA-256: `450127726a780dde18330f1e9b71c4db2d1f45b25ea1aae351e19484427c6510`
- artifacts/cnn-v1/figures/04-regimes.png SHA-256: `f79fd4385b5ef8d25ccdae494f2850529899d630b798ddda12d845a6f49ac54b`
- artifacts/cnn-v1/figures/05-folds.png SHA-256: `600406413c2ed6c5f023f1b8dab3f2e9605321ae5258dc523c862dc025573dc8`
- artifacts/cnn-v1/figures/06-oof-confusion.png SHA-256: `266cffe95e36cc2f20706ca4383a3965d76222be96724d9c6a7b94220ad1e046`
- artifacts/cnn-v1/figures/07-validation-confusion.png SHA-256: `b2430e308fd366a2988a5401e6777bad5ae0f4024091906285f78015b6ad57ca`
- artifacts/cnn-v1/figures/08-class.png SHA-256: `81849205252e7e460158730c3012fb413dc926ed5e4c3c94a981942491d150c8`
- artifacts/cnn-v1/figures/09-svm-cnn.png SHA-256: `478d9e8cd80672087753db270c9f1cb7b2d26b82d3d6ad695ccdd16206033d88`
- artifacts/cnn-v1/figures/10-resources.png SHA-256: `928905599e476b18683bbdc52ba84c6284fe80c5f8ef285ba7914f6060889cfd`
