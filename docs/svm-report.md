# Phase 04 — Recording-level MFCC SVM baseline

The approved Phase 03 baseline da3e354baf5bf6888394ad6b5e5bda0706882856 and its Phase 02 parent matched local and remote history. The 17 approved file hashes, frozen membership and all 1,186 cache entries and receipts passed verification. The loader consumes only finite float32 summarized MFCC vectors of dimension 80 and validates source ID, label, speaker, variant, partition, key, receipt and numerical provenance. Original waveform and all approved artifacts remain intact. Train has 448 originals, 530 clean and 534 augmented windows; separate validation has 112 originals and 122 clean windows. Internal test and TESS remain reserved for later authorized evaluation.

The 40 orthonormal DCT-II MFCC coefficients of log-Mel power are summarized with padding-aware means and population deviations. Standardization subtracts weighted fitting means and divides by weighted fitting standard deviations, preventing different coefficient scales dominating the margin. A linear SVM maximizes the regularized margin in the standardized space; the RBF SVM uses exp(-gamma times squared Euclidean distance). Scikit-learn SVC uses multiclass one-vs-one internally with OVR decision scores for aggregation. No probability estimation or class weighting was used.

## Frozen experiment

Seed 42 SHA-256 ranking of namespaced IDs within publisher actor categories yields four disjoint scoring folds, with 4 scoring and 12 fitting speakers each. Each contains 112 scoring originals (32 angry, 32 happy, 32 sad, 16 neutral). Fold fitting uses training speakers only. Each clean original appears once in pooled OOF. Both regimes use these folds. Fitting weights assign equal total mass per original; for augmented experiments each variant gets half, divided by its windows. We normalize weights to mean one within each fitting fold and apply the same weights to the scaler and SVM. Scoring uses clean windows exclusively, averaging canonical OVR decision scores per recording and using the first class for exact ties. Scores are not calibrated probabilities. Undefined class metrics use zero. No model selection involved separate validation.

| Fold | Scoring actor IDs | Male / female | Fitting speakers |
| --- | --- | ---: | ---: |
| 1 | 06, 09, 10, 21 | 2 / 2 | 12 |
| 2 | 01, 03, 16, 24 | 2 / 2 | 12 |
| 3 | 05, 11, 18, 20 | 2 / 2 | 12 |
| 4 | 04, 12, 22, 23 | 1 / 3 | 12 |

Linear C = 0.1, 1, 10, 100. RBF uses the same C values and gamma = scale, 0.001, 0.01, 0.1. Twenty candidates per regime, 160 fold fits total. Select highest pooled macro-F1, then UAR, accuracy, clean-only, linear, lower C and stable grid order. The configuration and fold lock were frozen before scoring.

## Complete candidate search

All values below are recording-level fractions. The local search.json preserves all per-fold and pooled per-class precision, recall, F1, support, confusion matrices, fit times and predictions, plus secondary window diagnostics. SDs are population SD across folds.

| Regime | Kernel | C | Gamma | Pooled accuracy | Pooled macro-F1 | Pooled UAR | Fold macro-F1 mean ± SD | Fit seconds total |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| clean | linear | 0.1 | — | 0.4978 | 0.4713 | 0.4707 | 0.4512 ± 0.0336 | 0.370 |
| clean | linear | 1 | — | 0.5134 | 0.4948 | 0.4980 | 0.4810 ± 0.0546 | 0.087 |
| clean | linear | 10 | — | 0.4978 | 0.4788 | 0.4805 | 0.4654 ± 0.0510 | 0.095 |
| clean | linear | 100 | — | 0.4978 | 0.4788 | 0.4805 | 0.4654 ± 0.0510 | 0.096 |
| clean | rbf | 0.1 | scale | 0.4420 | 0.3557 | 0.3867 | 0.3513 ± 0.0359 | 0.061 |
| clean | rbf | 0.1 | 0.001 | 0.3996 | 0.3145 | 0.3496 | 0.3144 ± 0.0343 | 0.055 |
| clean | rbf | 0.1 | 0.01 | 0.4353 | 0.3500 | 0.3809 | 0.3459 ± 0.0313 | 0.056 |
| clean | rbf | 0.1 | 0.1 | 0.3348 | 0.2476 | 0.2930 | 0.1845 ± 0.0595 | 0.062 |
| clean | rbf | 1 | scale | 0.5022 | 0.4593 | 0.4609 | 0.4463 ± 0.0508 | 0.057 |
| clean | rbf | 1 | 0.001 | 0.4621 | 0.3713 | 0.4043 | 0.3694 ± 0.0309 | 0.053 |
| clean | rbf | 1 | 0.01 | 0.5179 | 0.4756 | 0.4766 | 0.4622 ± 0.0558 | 0.055 |
| clean | rbf | 1 | 0.1 | 0.3103 | 0.1681 | 0.2715 | 0.1651 ± 0.0371 | 0.065 |
| clean | rbf | 10 | scale | 0.5000 | 0.4734 | 0.4727 | 0.4527 ± 0.0453 | 0.072 |
| clean | rbf | 10 | 0.001 | 0.4844 | 0.4528 | 0.4512 | 0.4352 ± 0.0483 | 0.050 |
| clean | rbf | 10 | 0.01 | 0.5000 | 0.4753 | 0.4746 | 0.4481 ± 0.0589 | 0.066 |
| clean | rbf | 10 | 0.1 | 0.2991 | 0.1393 | 0.2617 | 0.1378 ± 0.0309 | 0.069 |
| clean | rbf | 100 | scale | 0.5000 | 0.4734 | 0.4727 | 0.4527 ± 0.0453 | 0.073 |
| clean | rbf | 100 | 0.001 | 0.4933 | 0.4708 | 0.4688 | 0.4445 ± 0.0523 | 0.058 |
| clean | rbf | 100 | 0.01 | 0.5000 | 0.4753 | 0.4746 | 0.4482 ± 0.0589 | 0.065 |
| clean | rbf | 100 | 0.1 | 0.2991 | 0.1393 | 0.2617 | 0.1378 ± 0.0309 | 0.067 |
| augmented | linear | 0.1 | — | 0.4955 | 0.4699 | 0.4688 | 0.4474 ± 0.0416 | 0.139 |
| augmented | linear | 1 | — | 0.4754 | 0.4511 | 0.4512 | 0.4338 ± 0.0396 | 0.317 |
| augmented | linear | 10 | — | 0.4621 | 0.4400 | 0.4414 | 0.4275 ± 0.0602 | 1.985 |
| augmented | linear | 100 | — | 0.4754 | 0.4485 | 0.4492 | 0.4365 ± 0.0234 | 7.446 |
| augmented | rbf | 0.1 | scale | 0.3996 | 0.3251 | 0.3496 | 0.3121 ± 0.0185 | 0.183 |
| augmented | rbf | 0.1 | 0.001 | 0.3929 | 0.3128 | 0.3438 | 0.3124 ± 0.0447 | 0.183 |
| augmented | rbf | 0.1 | 0.01 | 0.3996 | 0.3247 | 0.3496 | 0.3130 ± 0.0195 | 0.179 |
| augmented | rbf | 0.1 | 0.1 | 0.2924 | 0.1305 | 0.2559 | 0.1260 ± 0.0249 | 0.205 |
| augmented | rbf | 1 | scale | 0.4866 | 0.4407 | 0.4473 | 0.4316 ± 0.0168 | 0.178 |
| augmented | rbf | 1 | 0.001 | 0.4777 | 0.3881 | 0.4180 | 0.3861 ± 0.0289 | 0.168 |
| augmented | rbf | 1 | 0.01 | 0.4844 | 0.4373 | 0.4434 | 0.4273 ± 0.0249 | 0.170 |
| augmented | rbf | 1 | 0.1 | 0.3103 | 0.1607 | 0.2715 | 0.1560 ± 0.0394 | 0.239 |
| augmented | rbf | 10 | scale | 0.5156 | 0.4821 | 0.4844 | 0.4650 ± 0.0134 | 0.196 |
| augmented | rbf | 10 | 0.001 | 0.4844 | 0.4510 | 0.4512 | 0.4378 ± 0.0471 | 0.146 |
| augmented | rbf | 10 | 0.01 | 0.5000 | 0.4688 | 0.4707 | 0.4495 ± 0.0305 | 0.184 |
| augmented | rbf | 10 | 0.1 | 0.2991 | 0.1378 | 0.2617 | 0.1370 ± 0.0163 | 0.230 |
| augmented | rbf | 100 | scale | 0.5045 | 0.4723 | 0.4746 | 0.4570 ± 0.0213 | 0.203 |
| augmented | rbf | 100 | 0.001 | 0.4866 | 0.4606 | 0.4648 | 0.4361 ± 0.0346 | 0.146 |
| augmented | rbf | 100 | 0.01 | 0.5089 | 0.4827 | 0.4844 | 0.4681 ± 0.0201 | 0.184 |
| augmented | rbf | 100 | 0.1 | 0.2991 | 0.1378 | 0.2617 | 0.1370 ± 0.0163 | 0.225 |

## Selected model and grouped performance

The clean-only linear SVM (C=1) won. The strongest augmented candidate was RBF C=100 gamma=0.01, with pooled macro-F1 0.4827 versus 0.4948 for the winner. Augmentation did not improve the best result under this grid. The majority baseline predicts angry from the tied fitting-original class counts resolved in canonical class order.

| Fold | Accuracy | Macro-F1 | UAR | Fit windows | Score windows | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5179 | 0.5099 | 0.5156 | 386 | 144 | 0.0199 |
| 2 | 0.5893 | 0.5467 | 0.5547 | 391 | 139 | 0.0254 |
| 3 | 0.4911 | 0.4675 | 0.5156 | 405 | 125 | 0.0198 |
| 4 | 0.4554 | 0.3999 | 0.4062 | 408 | 122 | 0.0218 |

| Evaluation | Accuracy | Macro-F1 | UAR |
| --- | ---: | ---: | ---: |
| Pooled OOF SVM | 0.5134 | 0.4948 | 0.4980 |
| OOF reference | 0.2857 | 0.1111 | 0.2500 |
| Separate validation SVM | 0.5089 | 0.4698 | 0.4766 |
| Validation reference | 0.2857 | 0.1111 | 0.2500 |

### Pooled OOF per-class results

| Emotion | Precision | Recall | F1 | Support | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Angry | 0.7131 | 0.6797 | 0.6960 | 128 | 41 |
| Happy | 0.4404 | 0.3750 | 0.4051 | 128 | 80 |
| Sad | 0.4930 | 0.5469 | 0.5185 | 128 | 58 |
| Neutral | 0.3333 | 0.3906 | 0.3597 | 64 | 39 |

Confusion matrix, rows true and columns predicted in the approved class order.

| True / predicted | Angry | Happy | Sad | Neutral |
| --- | ---: | ---: | ---: | ---: |
| Angry | 87 | 25 | 12 | 4 |
| Happy | 24 | 48 | 35 | 21 |
| Sad | 7 | 26 | 70 | 25 |
| Neutral | 4 | 10 | 25 | 25 |

### Separate validation per-class results

| Emotion | Precision | Recall | F1 | Support | Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Angry | 0.5897 | 0.7188 | 0.6479 | 32 | 9 |
| Happy | 0.4872 | 0.5938 | 0.5352 | 32 | 13 |
| Sad | 0.4783 | 0.3438 | 0.4000 | 32 | 21 |
| Neutral | 0.3636 | 0.2500 | 0.2963 | 16 | 12 |

Confusion matrix, rows true and columns predicted in the approved class order.

| True / predicted | Angry | Happy | Sad | Neutral |
| --- | ---: | ---: | ---: | ---: |
| Angry | 23 | 5 | 3 | 1 |
| Happy | 11 | 19 | 2 | 0 |
| Sad | 4 | 11 | 11 | 6 |
| Neutral | 1 | 4 | 7 | 4 |

## Error analysis

The OOF model most often confuses happy with sad (35) and sad with happy (26). Validation happy-to-angry and sad-to-happy each occurred 11 times. Neutral has the lowest validation recall (0.25), with 7 of 16 neutral recordings labeled sad. Window accuracy is 0.5189 OOF and 0.5410 validation, versus recording accuracy 0.5134 and 0.5089. Windows are correlated secondary diagnostics.

| Validation actor | Correct / 28 |
| --- | ---: |
| 02 | 15 / 28 |
| 13 | 18 / 28 |
| 14 | 17 / 28 |
| 17 | 7 / 28 |

The four-speaker validation sample is small. Actors 02 and 14 had prior descriptive training EDA exposure before the approved representation amendment, and the internal test has uneven representation. Acted emotional labels and repeated scripted phrases constrain generalization to real customer calls. These figures are validation outcomes only. No calibration, abstention, latency, internal-test or TESS evaluation was performed.

## Model and reproducibility

The selected weighted StandardScaler and SVC were fitted fresh using all 448 clean training originals (530 windows). Fit took 0.05157 s, the local trusted Joblib artifact occupies 109,939 bytes and SHA-256 is `d615ce1504be899f4a2124105aa13a873dca7759becf0734b10dafe65943dd86`. Joblib deserialization is unsafe for untrusted sources; verify the hash and load only trusted local artifacts. Independent selected-candidate grouped CV and refitting yielded exactly identical OOF and validation decision scores, predictions and metrics. The second serialized model was byte-identical. Both reloads reproduced validation predictions.

- fold_sha256: `f36b46a168ed45a39405e598b31120f5ef4f002f8a1fff2d434f837c7ad20bf3`
- experiment_config_sha256: `0597ea382063f224f4603e79f89a43dedee777d1925a5a328f48564fedcbde19`
- partition_lock: `7c1af85c357cdaee2e82d401c07976d4c3e8468f29deca42722832d5fbb3d9df`

Runtime Python 3.13.16 on Windows-10-10.0.19045-SP0, Intel64 Family 6 Model 142 Stepping 12, GenuineIntel. Numerical threads limited to one. Versions: joblib 1.6.0, numpy 2.5.5, scikit-learn 1.10.0, scipy 1.18.1, threadpoolctl 3.8.0. The scikit-learn 1.10.0 run emitted FutureWarnings for the explicit probability=False parameter and future metric average default; the locked version behavior is verified.

## Outputs and reproduction

From the repository root with the approved features and interpreter, run python scripts/train_svm.py. For a separate local experiment use --run-id svm-reproduction. Eight figures are generated in the corresponding artifacts directory, covering regimes, kernels, search, fold metrics, OOF and validation confusion, class metrics and errors. The model metadata, search, selection, validation and reproducibility records stay local. SHA-256 values for the generated evidence follow.

- artifacts/svm/search.json: `13d2e4e527704179fd6fcf769e76a29b773475ded47b56ee9914c4c3d827e17d`
- artifacts/svm/selection.json: `8020b5ce7426bd2971bbdded7defcb550520b8ad383f453cbeadf6b026a5fa9a`
- artifacts/svm/validation.json: `e3d7103f362636b919a13845b1af81b1892852ced811aeabc92b3b66075a067e`
- artifacts/svm/reproducibility.json: `8018157f7fa87571a088ae8a425be02afd74756de40990d71437e0df66a02f59`
- models/svm/metadata.json: `7bddfe3c61f1a3c55a607c51d9d1d41625686cc38cbebbb63e16cd708f592c4c`

A second complete 40-candidate CLI run in separate svm-reproduction directories reproduced all candidate pooled metrics, fold summaries, OOF and window decision scores, selected configuration, validation manifest bytes, and exact model bytes. Both runs remain locally available. Runtime fit durations differ as expected.

The full selection grid and class metrics remain in the original evidence; no candidate was retuned after validation. The verified model reproduces results under the locked same-environment numerical stack. Cross-platform floating point identity has not been demonstrated.

## Scientific acceptance and interpretation

The pooled out-of-fold scores served as model-selection results over 40 candidates and may be optimistically biased by that selection. Separate validation estimates apply to 112 clean recordings from four designated speakers, distinct from internal-test results. Augmentation did not improve the best SVM candidate within this search grid. No conclusion about augmentation effectiveness for CNN or CNN-BiGRU has been established. SVM decision scores are uncalibrated. The validation speaker population is small, and acted emotional speech cannot establish real-world customer-support performance. Calibration, abstention, internal testing and TESS evaluation remain deferred. The documented prior descriptive exposure of actors 02 and 14 and internal-test demographic imbalance remain limitations.

The final local Pytest run passed all 104 tests with three FutureWarnings under scikit-learn 1.10.0. Two warnings arose from explicit probability=False in the linear and RBF reload tests; the parameter is deprecated for future removal. Probability estimation remained disabled in this pinned version. The third warning concerns the future precision_recall_fscore_support average default. Current per-class behavior was verified against independent confusion-matrix calculations. These are non-blocking API deprecation warnings under the pinned version and were retained in test output.

Final independent audit verified all 17 prior artifact hashes and 1,186 cache/receipt pairs, manually recalculated the confusion matrices and class metrics for all 40 candidates and 160 folds, and checked both full search runs. OOF correct predictions were 230 of 448 and validation correct predictions were 57 of 112. The trusted model reload reproduced the stored recording and window decision scores exactly, including the weighted scaler statistics. The raw experiment TOML SHA-256 is `2462a3c82ef29841d98cc679637eb8b21c644c986dad516a3fd6e1cc8cbfba35`. The canonical experiment configuration hash is recorded above.
