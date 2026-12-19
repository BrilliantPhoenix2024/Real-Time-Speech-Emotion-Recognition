"""Deterministic corpus audit and separate role-specific CSV manifests."""

import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

import soundfile as sf

from . import LABELS, ROLES, Excluded, ravdess, tess
from .download import ARCHIVES, MD5, ROOT, URLS, digest, inspect_zip, tess_checks
from .validation import audio_info, duplicates

EXPECTED = {"ravdess": (24, [192, 192, 192, 96]), "tess": (2, [400] * 4)}
FIELDS = (
    "recording_id dataset relative_path speaker_id emotion emotion_id intensity "
    "statement_id repetition container sample_rate channels duration_seconds number_of_samples "
    "file_size_bytes sha256 decoded_sha256 validation_status dataset_role"
).split()


def scan(dataset, folder, inventory):
    parser = {"ravdess": ravdess.parse, "tess": tess.parse}[dataset]
    rows, excluded, invalid = [], [], []
    if folder.is_symlink() or folder.is_junction():
        raise ValueError("linked audio directory")
    actual = {p.name for p in folder.iterdir()} if folder.is_dir() else set()
    for name in sorted(actual | inventory.keys()):
        path = folder / name
        try:
            if name not in inventory:
                raise ValueError("unexpected file outside publisher inventory")
            if path.is_symlink() or not path.is_file():
                raise ValueError("missing or linked recording")
            if digest(path) != inventory[name]:
                raise ValueError("file differs from verified archive")
            row = parser(name)
            row.update(
                audio_info(path),
                relative_path=f"data/raw/{dataset}/audio/{name}",
                validation_status="valid",
            )
            rows.append(row)
        except Excluded as error:
            excluded.append([name, str(error)])
        except (ValueError, OSError, sf.SoundFileError) as error:
            invalid.append([name, str(error).replace(str(folder), dataset)])
    return rows, dict(
        discovered=len(actual),
        excluded=excluded,
        invalid=invalid,
        exclusion_counts=Counter(reason for _, reason in excluded),
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda x: x["recording_id"]))
    return digest(path)


def audit():
    output = Path("artifacts/data_validation")
    manifests = Path("data/manifests")
    for folder in (output, manifests):
        folder.mkdir(parents=True, exist_ok=True)
    reports = {}
    groups = {}
    for dataset in ROLES:
        folder = ROOT / dataset
        archive = folder / ARCHIVES[dataset]
        report = reports[dataset] = dict(
            source=URLS[dataset],
            role=ROLES[dataset],
            license="CC BY-NC-SA 4.0" if dataset == "ravdess" else "CC BY-NC 4.0 (Borealis v1)",
            status="failed",
            partials=sorted(p.name for p in folder.glob("*.part")),
        )
        try:
            checks = tess_checks(folder / "metadata.json") if dataset == "tess" else None
            inventory = inspect_zip(archive, checks)
            report.update(
                archive_sha256=digest(archive),
                archive_files=len(inventory),
                publisher_md5=MD5 if checks is None else "all 2800 WAVs matched",
                archive_status="verified",
                download_status="present",
            )
            groups[dataset], details = scan(dataset, folder / "audio", inventory)
            report.update(details)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            report["error"] = str(error)
    duplicate_groups = duplicates([r for rows in groups.values() for r in rows])
    for dataset, rows in groups.items():
        report = reports[dataset]
        speakers, counts = EXPECTED[dataset]
        expected = dict(zip(LABELS, counts, strict=True))
        classes = Counter(row["emotion"] for row in rows)
        observed = len({row["speaker_id"] for row in rows})
        report.update(
            retained=len(rows),
            classes=classes,
            speakers=observed,
            expected_classes=expected,
            expected_speakers=speakers,
            containers=Counter(r["container"] for r in rows),
            validation_counts=Counter(r["validation_status"] for r in rows),
            sample_rates=Counter(r["sample_rate"] for r in rows),
            channels=Counter(r["channels"] for r in rows),
            missing_metadata={k: n for k in FIELDS if (n := sum(r[k] is None for r in rows))},
            manifest_sha256=write_csv(manifests / f"{dataset}.csv", rows),
        )
        if (
            classes == expected
            and observed == speakers
            and not report["invalid"]
            and all(r["validation_status"] in {"valid", "publisher_duplicate"} for r in rows)
        ):
            report["status"] = (
                "passed_with_flags"
                if any(
                    r["validation_status"] != "valid"
                    or r["channels"] != 1
                    or r["container"] != "WAV"
                    for r in rows
                )
                else "passed"
            )
    flags = [
        dict(
            recording_id=r["recording_id"],
            channels=r["channels"],
            container=r["container"],
            status=r["validation_status"],
        )
        for rows in groups.values()
        for r in rows
        if r["container"] != "WAV" or r["channels"] != 1 or r["validation_status"] != "valid"
    ]
    summary = dict(datasets=reports, duplicates=duplicate_groups, flags=flags)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    for dataset, report in reports.items():
        print(dataset, {k: v for k, v in report.items() if k not in ("excluded", "invalid")})
    return all(r["status"] in {"passed", "passed_with_flags"} for r in reports.values())
