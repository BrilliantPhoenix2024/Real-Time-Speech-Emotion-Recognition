# Phase 01 dataset audit

Both publisher archives were present and passed integrity checks. See the [data guide](../data/README.md) for reproduction commands, citations, terms, filename rules and recovery. No original was altered. TESS is reserved for final external evaluation.

| Measured quantity | RAVDESS speech | TESS |
| --- | ---: | ---: |
| Discovered audio files | 1,440 | 2,800 |
| Excluded by label | 768 | 1,200 |
| Retained / expected | 672 / 672 | 1,600 / 1,600 |
| Speakers / expected | 24 / 24 | 2 / 2 |
| Angry (0) | 192 | 400 |
| Happy (1) | 192 | 400 |
| Sad (2) | 192 | 400 |
| Neutral (3) | 96 | 400 |
| Invalid or corrupt | 0 | 0 |
| Sample rate (Hz) | 48,000 | 24,414 |
| Mono / stereo | 671 / 1 | 1,600 / 0 |
| WAV / AIFF | 672 / 0 | 1,599 / 1 |

Every class matched its expected count. RAVDESS excludes 192 each for calm, disgust, fearful and surprised. The speech archive contains no songs or video. TESS excludes 400 each for disgust, fear and pleasant surprise. RAVDESS has complete manifest metadata. All TESS rows leave intensity and repetition empty because the source does not specify them.

## Both audits passed with flags

All extracted bytes matched the archive inventories. The RAVDESS ZIP matched Zenodo MD5 and all 2,800 TESS audio members matched Borealis MD5 values after the documented bite filename reconciliation. Every retained recording decoded with positive length and finite samples. No duplicate recording IDs or cross-corpus matches were found.

- RAVDESS 03-01-03-01-02-01-07.wav and 03-01-03-01-02-02-07.wav are the only duplicate pair by both file and decoded SHA-256. Both actor 07 happy repetitions exist in the verified source. Their origin beyond that is unknown. Both remain flagged as publisher_duplicate. There are 671 distinct retained RAVDESS audio hashes. Counting both gives this performance extra weight. Decide how to handle it before modeling and keep the pair together.
- RAVDESS 03-01-03-01-02-01-20.wav is stereo in the source. It was decoded unchanged.
- TESS YAF_germ_angry.wav contains AIFF despite its suffix. The publisher checksum matches. The decoder identified its actual container and preserved the original.
- Borealis V1 lists CC BY-NC 4.0 while the Toronto item lists CC BY-NC-ND 4.0. Keep recordings local and clarify rights before sharing adaptations. RAVDESS uses CC BY-NC-SA 4.0.

## Local SHA-256 evidence

The generated CSVs and detailed JSON remain ignored. The TESS ZIP hash identifies this download because batch packaging may vary.

- ravdess archive `5d208e01632cc3e5242106fa2af3273e6dc5239fb8143131979ac74c4aa40657`
- data/manifests/ravdess.csv `0597b623f51d888cc1bd121d61db453a6bebc2d1ead4896132706ddcd45bc792`
- tess archive `5e5e2b8a08c3af1724a72b3854cd1eb09678949e74dd47d1d16247df67f5e732`
- data/manifests/tess.csv `36be6a82861eb0e24ebd31a610cc09516d197044f7335650a0dd4dc5423d12c8`
