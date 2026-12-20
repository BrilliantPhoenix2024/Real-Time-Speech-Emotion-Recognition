import argparse

from ser.features.pipeline import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partition", choices=("train", "validation"), required=True)
    parser.add_argument("--variant", choices=("clean", "augmented"), default="clean")
    args = parser.parse_args()
    run(args.partition, args.variant)
