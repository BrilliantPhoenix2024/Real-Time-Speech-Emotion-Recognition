import argparse
from pathlib import Path

from ser.models.svm import run
from ser.models.svm_figures import generate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="svm", help="Unique local experiment directory")
    args = parser.parse_args()
    if not args.run_id.isascii() or not all(c.isalnum() or c in "-_" for c in args.run_id):
        parser.error("Use an ASCII alphanumeric run ID with optional hyphens or underscores")
    if not args.run_id:
        parser.error("Run ID cannot be empty")
    out = Path("artifacts") / args.run_id
    run(out, Path("models") / args.run_id)
    generate(out)
