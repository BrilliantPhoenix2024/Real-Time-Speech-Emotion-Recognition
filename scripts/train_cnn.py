import argparse
from pathlib import Path

from ser.models.cnn_training import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="cnn")
    args = parser.parse_args()
    if (
        not args.run_id
        or not args.run_id.isascii()
        or not all(c.isalnum() or c in "-_" for c in args.run_id)
    ):
        parser.error("Use a simple run ID")
    run(Path("artifacts") / args.run_id, Path("models") / args.run_id)
