# Reproduce the original-audio audit

Run from the repository root in PowerShell after the main README setup. Use the same Windows account for extraction and validation. Allow about 2 GB of free space and an internet connection for the first acquisition.

```powershell
.\.venv\Scripts\python.exe scripts/download_datasets.py
.\.venv\Scripts\python.exe scripts/validate_datasets.py
```

Use `--dataset ravdess` or `--dataset tess` on the download command for a single source. The validation command always checks both. It exits unsuccessfully on invalid files, unresolved duplicates, archive failures or count mismatches. Read the current JSON status before using any CSV. A previous CSV may still exist after archive failure.

## Sources and permissions

- Livingstone, S. R. & Russo, F. A. (2018). [RAVDESS v1.0.0](https://zenodo.org/records/1188976). [PLOS ONE 13(5), e0196391](https://doi.org/10.1371/journal.pone.0196391). [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) requires attribution and noncommercial use. Share adaptations under the same terms. The authors offer separate commercial licensing.
- Pichora-Fuller, M. K. & Dupuis, K. (2020). [Toronto emotional speech set (TESS), Borealis V1](https://doi.org/10.5683/SP2/E8H2MF). The [University of Toronto collection](https://tspace.library.utoronto.ca/handle/1807/24487) dates from 2010. Its [item record](https://utoronto.scholaris.ca/items/63300300-9a48-4087-8210-baa3332b46cf) directs batch users to this DOI. Borealis lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The Toronto item lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/), which restricts sharing adaptations. Both require attribution and prohibit commercial use under those licenses. Keep all audio local and seek clarification before distributing adaptations.

Credit authors, link the applicable license and identify changes when sharing permitted materials. Neither corpus establishes commercial deployment rights. Do not commit raw recordings or redistribute audio without explicit approval.

## Acquisition and recovery

The Zenodo speech-only file is `Audio_Speech_Actors_01-24.zip` (publisher MD5 `bc696df654c87fed845eb13823edef8a`). For manual recovery put it under `data/raw/ravdess/`. For TESS use the [Borealis v1 ZIP](https://borealisdata.ca/api/access/dataset/:persistentId/?persistentId=doi:10.5683/SP2/E8H2MF&version=1.0) and [publisher metadata](https://borealisdata.ca/api/datasets/:persistentId/?persistentId=doi:10.5683/SP2/E8H2MF) under `data/raw/tess/` as `TESS.zip` and `metadata.json`. Check the version before use. Borealis supplies per-file MD5s. A generated ZIP can differ in packaging between requests. Archive SHA-256 values are computed locally.

Rerun the download command to verify and extract. Partial transfers remain as ignored .part files and a retry starts fresh. Existing archives are checked and existing audio directories are preserved. If invalid, move the affected archive or directory aside for review before retrying. Extraction validates paths, sizes, duplicate basenames and CRCs. It flattens actor folders into one audio directory per dataset without changing WAV contents. The Borealis MANIFEST.TXT is archive metadata.

## Manifest conventions

The CSV files in `data/manifests/` use UTF-8, LF, recording-ID order and repository-relative paths. The detailed local `artifacts/data_validation/summary.json` includes per-file exclusions, errors, duplicate groups, counts and hashes. SHA-256 covers original bytes. Decoded hashes cover rate, channels and interleaved little-endian float64 samples without resampling. Sample counts are frames per channel. Empty metadata fields mean unavailable.

- Class indices follow the project config in order, angry 0, happy 1, sad 2, neutral 3. No abstention class is stored.
- RAVDESS uses modality 03, vocal channel 01 and original emotion codes 05, 03, 04, 01 respectively. Preserve intensity, statement, repetition and actor codes. Neutral has only normal intensity. Exclude calm, fearful, disgust and surprised.
- TESS uses OAF or YAF, target word and emotion. The word is the statement identifier. Intensity and repetition are unspecified. Exclude disgust, fear and ps (pleasant surprise). The [older neutral collection](https://utoronto.scholaris.ca/items/2532a255-8d3d-4d1d-a40a-201f84771f3c) and Borealis metadata list OA_bite_neutral.wav. The batch ZIP uses OAF_bite_neutral.wav. Both records and the WAV match MD5 `bc32cdf920bb82376687fe228c56bd30`. Only this verified alias is reconciled. Preserve the ZIP name.
- TESS is external_only. Never combine it with development data for fitting, calibration or selection. No speaker partitions exist yet.
