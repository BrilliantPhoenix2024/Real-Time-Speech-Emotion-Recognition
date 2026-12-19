"""Acquire only the approved publisher releases."""

import argparse
import zipfile

from ser.data.download import URLS, acquire

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=URLS)
    args = parser.parse_args()
    failed = False
    for dataset in [args.dataset] if args.dataset else URLS:
        try:
            acquire(dataset)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            print(f"{dataset} acquisition failed: {error}")
            failed = True
    raise SystemExit(int(failed))
