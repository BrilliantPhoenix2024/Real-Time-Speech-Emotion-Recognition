"""Inspect a project configuration without loading audio or models."""

import argparse
import json
from pathlib import Path

from ser.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        settings = load_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(settings, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
